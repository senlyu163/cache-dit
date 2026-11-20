"""Autotune the TileLang SVDQ W4A4 kernels on Jetson Thor (20 SMs, sm_110a).

For every requested ``MxNxK`` / rank / format the script sweeps the GEMM and producer configs,
measures them interleaved with CUDA-graph replays (median of trials, GPU-idle check) and stores the
winners in ``src/cache_dit/kernels/_tilelang/configs/thor_sm110.json`` keyed by
``kind|format|N|K|R|M-bucket``; ``_tuning.gemm_config`` / ``quant_config`` load them at runtime.

Usage::

  PYTHONPATH=src python tools/tilelang/autotune_svdq_thor.py --shape 4096x3072x3072 \\
      --shape 4096x12288x3072 --rank 32 --precision nvfp4
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench" / "kernels" / "tilelang"))

from _bench_util import bench_interleaved, other_gpu_processes  # noqa: E402

CONFIG_FILE = ROOT / "src" / "cache_dit" / "kernels" / "_tilelang" / "configs" / "thor_sm110.json"


def nvfp4_gemm_candidates():
  for bn, cm, g, mc in itertools.product((256, 128), (False, True), (1, 2, 4), (True, False)):
    stages = [4] if bn == 256 else [4, 6]
    for st in stages:
      yield dict(block_N=bn, num_stages=st, group_size=g, column_major=cm, cluster_m=mc,
                 w_evict_last=True, direct_store=True)


def int4_gemm_candidates():
  for cm, g, st in itertools.product((False, True), (1, 2, 4), (3, 4)):
    yield dict(block_N=128, num_stages=st, group_size=g, column_major=cm)


def quant_candidates():
  for st, nsub, staged in itertools.product((3, 4), (1, 2), (True, False)):
    if nsub == 1 and staged:
      continue
    yield dict(num_stages=st, sub_tiles=nsub, x_evict_first=True, staged_store=staged)


def tune_shape(m, n, k, rank, fp4, trials):
  from cache_dit.kernels._tilelang import _layouts as L
  from cache_dit.kernels._tilelang import _tuning
  from cache_dit.kernels._tilelang.svdq_quant import quantize_w4a4

  dev = "cuda"
  rp = L.rank_pad(rank)
  dt = torch.bfloat16
  x = torch.randn(m, k, device=dev, dtype=dt)
  rs = torch.ones(k, device=dev)
  pd = torch.randn(max(rank, 16), k, device=dev, dtype=dt) * 0.05
  qa = torch.randint(0, 255, (m, k // 2), dtype=torch.uint8, device=dev)
  w = torch.randint(0, 255, (n, k // 2), dtype=torch.uint8, device=dev)
  la = torch.randn(m, max(rp, 64), device=dev, dtype=dt)
  lu = torch.randn(n, max(rp, 64), device=dev, dtype=dt)
  bias = torch.zeros(n, device=dev, dtype=dt)
  out = torch.empty(m, n, device=dev, dtype=dt)
  if fp4:
    asf = torch.full((L.sf_atom_bytes(m, k),), 0x38, dtype=torch.uint8, device=dev)
    wsf = torch.full((L.sf_atom_bytes(n, k),), 0x38, dtype=torch.uint8, device=dev)
    sc = torch.ones(n, device=dev)
  else:
    asf = torch.full((k // 64, L.ceil_div(m, 128) * 128), 0.01, dtype=dt, device=dev)
    wsf = torch.full((k // 64, n), 0.01, dtype=dt, device=dev)
  qs = torch.empty_like(asf)
  P = lambda t: t.data_ptr()  # noqa: E731

  gemm_fns, quant_fns = {}, {}
  if fp4:
    from cache_dit.kernels._tilelang.svdq_nvfp4 import gemm_w4a4_fp4

    for cfg in nvfp4_gemm_candidates():
      try:
        kern = gemm_w4a4_fp4(m, n, k, rp, rank, True, True, **cfg)
      except Exception as exc:  # pragma: no cover - smem / config limits
        print("skip", cfg, str(exc).splitlines()[0][:120])
        continue
      gemm_fns[json.dumps(cfg, sort_keys=True)] = (
        lambda kern=kern: kern(P(qa), P(asf), P(w), P(wsf), P(la) if rank else 0,
                               P(lu) if rank else 0, P(sc), P(bias), P(out)))
  else:
    from cache_dit.kernels._tilelang.svdq_int4 import gemm_w4a4_int4

    for cfg in int4_gemm_candidates():
      kern = gemm_w4a4_int4(m, n, k, rp, rank, True, "bfloat16", **cfg)
      gemm_fns[json.dumps(cfg, sort_keys=True)] = (
        lambda kern=kern: kern(P(qa), P(asf), P(w), P(wsf), P(la) if rank else 0,
                               P(lu) if rank else 0, P(bias), P(out)))
  for cfg in quant_candidates():
    kern = quantize_w4a4(m, k, rank, max(rp, 64), fp4, "bfloat16", True, False, cfg["num_stages"],
                         cfg["sub_tiles"], cfg["x_evict_first"], cfg["staged_store"])
    quant_fns[json.dumps(cfg, sort_keys=True)] = (
      lambda kern=kern: kern(P(x), P(rs), P(pd), P(qa), P(qs), P(la)))

  results = {}
  for kind, fns in (("gemm", gemm_fns), ("quant", quant_fns)):
    t = bench_interleaved(fns, iters=10, trials=trials)
    best = min(t, key=t.get)
    default = (_tuning.default_gemm_config(m, n, k, rank, fp4)
               if kind == "gemm" else _tuning.default_quant_config(m, k, rank, fp4))
    t_def = t.get(json.dumps(default, sort_keys=True))
    key = _tuning._key(kind, fp4, n if kind == "gemm" else 0, k, rank, m)
    results[key] = {"config": json.loads(best), "us": t[best], "default_us": t_def}
    print(f"{key}: best {t[best]:.1f} us {best}  (heuristic: {t_def})", flush=True)
  return results


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--shape", action="append", required=True)
  parser.add_argument("--rank", action="append", type=int, default=None)
  parser.add_argument("--precision", action="append", choices=("nvfp4", "int4"), default=None)
  parser.add_argument("--trials", type=int, default=5)
  parser.add_argument("--output", default=str(CONFIG_FILE))
  args = parser.parse_args()
  busy = other_gpu_processes()
  if busy:
    print(f"WARNING: other GPU processes {busy}: tuning results may be distorted")
  path = Path(args.output)
  data = json.loads(path.read_text()) if path.is_file() else {"configs": {}, "timings": {}}
  for precision in args.precision or ["nvfp4"]:
    for shape in args.shape:
      m, n, k = (int(v) for v in shape.lower().split("x"))
      for rank in args.rank or [32]:
        for key, r in tune_shape(m, n, k, rank, precision == "nvfp4", args.trials).items():
          data["configs"][key] = r["config"]
          data["timings"][key] = {"us": r["us"], "heuristic_us": r["default_us"]}
  data["device"] = torch.cuda.get_device_name()
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
  print(f"wrote {path}")


if __name__ == "__main__":
  main()
