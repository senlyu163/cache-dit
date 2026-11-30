"""Autotune the TileLang SVDQ NVFP4 kernels on Jetson Thor (20 SMs, sm_110a).

For every ``MxNxK`` / rank the script measures candidate configs *in the end-to-end setting* of a
real network: ``--layers`` independent layers (own weights, own inputs) are cycled through, so
weights and activations are not L2 resident, and each GEMM runs right after its producer (the
codes it reads are as hot as in inference). It first picks the GEMM config that minimizes
``quantize + GEMM`` with the default producer, then the producer config with that GEMM, and
stores the winners in ``src/cache_dit/kernels/_tilelang/configs/thor_sm110.json`` keyed by
``kind|N|K|R|M-bucket``; ``_tuning.gemm_config`` / ``quant_config`` load them at runtime.

Usage::

  PYTHONPATH=src python tools/tilelang/autotune_svdq_thor.py --shape 4096x3072x3072 \\
      --shape 4096x12288x3072 --rank 32
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench" / "kernels" / "tilelang"))

from _bench_util import _graph, other_gpu_processes  # noqa: E402

CONFIG_FILE = ROOT / "src" / "cache_dit" / "kernels" / "_tilelang" / "configs" / "thor_sm110.json"


def gemm_candidates(m: int, n: int, k: int):
  """Candidate GEMM configs: tile order x panel width x L2 policies (2-CTA, plus 1-CTA refs)."""

  from cache_dit.kernels._tilelang._layouts import ceil_div

  n_tiles = ceil_div(n, 256)
  pairs = ceil_div(ceil_div(m, 128), 2)
  seen = set()
  base = {"block_N": 256, "num_stages": 4, "cta2": True, "out_policy": "evict_first"}
  for raster, swizzles, pols in (
    ("n", sorted({1, 2, 4, min(8, pairs)}), ((None, "evict_last"), (None, None))),
    ("m", sorted({1, 2, 4, min(8, n_tiles),
                  n_tiles}), ((("evict_last", None)), (None, "evict_last"), (None, None))),
  ):
    for sw in swizzles:
      for a_pol, w_pol in pols:
        cfg = dict(base, raster=raster, swizzle=sw, a_policy=a_pol, w_policy=w_pol)
        key = json.dumps(cfg, sort_keys=True)
        if key not in seen:
          seen.add(key)
          yield cfg
  yield dict(base, raster="n", swizzle=2, a_policy=None, w_policy="evict_last", num_stages=5)
  yield dict(base,
             raster="n",
             swizzle=2,
             a_policy=None,
             w_policy="evict_last",
             cta2=False,
             cluster=2)


def quant_candidates():
  for stage_k, stages in ((256, 4), (128, 3), (128, 4)):
    for x_pol, q_pol in (("evict_first", "evict_last"), (None, "evict_last"), ("evict_first", None),
                         (None, None)):
      yield {"num_stages": stages, "stage_k": stage_k, "x_policy": x_pol, "q_policy": q_pol}


def _median_times(fns: dict, calls: int, trials: int) -> dict:
  graphs = {k: _graph(f, calls) for k, f in fns.items()}
  for g in graphs.values():
    g.replay()
  torch.cuda.synchronize()
  samples = {k: [] for k in graphs}
  s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
  for _ in range(trials):
    for k, g in graphs.items():
      s.record()
      g.replay()
      e.record()
      e.synchronize()
      samples[k].append(s.elapsed_time(e) * 1000 / calls)
  return {k: statistics.median(v) for k, v in samples.items()}


def tune_shape(m, n, k, rank, layers, trials):
  from cache_dit.kernels._tilelang import _layouts as L
  from cache_dit.kernels._tilelang import _tuning
  from cache_dit.kernels._tilelang._compile import ptr
  from cache_dit.kernels._tilelang.svdq import _rcp_smooth
  from cache_dit.kernels._tilelang.svdq_nvfp4 import gemm_w4a4_fp4
  from cache_dit.kernels._tilelang.svdq_quant import quant_scratch, quantize_w4a4

  dev = "cuda"
  rp = L.rank_pad(rank)
  rd = max(rp, 64)
  g = torch.Generator().manual_seed(0)
  m_pad = L.ceil_div(m, 128) * 128
  xs = [torch.randn(m, k, device=dev, dtype=torch.bfloat16) for _ in range(layers)]
  rs = _rcp_smooth((torch.rand(k, generator=g) + 0.5).to(torch.bfloat16).to(dev))
  pdt = (torch.randn(rank, k, generator=g) * 0.05).to(torch.bfloat16).to(dev) if rank else None
  qw = [
    torch.randint(0, 256, (n, k // 2), generator=g, dtype=torch.uint8).to(dev)
    for _ in range(layers)
  ]
  qw = [L.tile_codes(w) if L.codes_tiled(k) else w for w in qw]
  ws = [
    L.pack_sf_atoms((torch.rand(n, k // 16, generator=g) + 0.5).to(torch.float8_e4m3fn).to(dev))
    for _ in range(layers)
  ]
  lu = [(torch.randn(n, rp, generator=g) * 0.1).to(torch.bfloat16).to(dev) for _ in range(layers)]
  sc = torch.rand(n, generator=g).to(dev)
  bias = torch.randn(n, generator=g).to(torch.bfloat16).to(dev)
  qa = [torch.empty(m_pad, k // 2, dtype=torch.uint8, device=dev) for _ in range(layers)]
  asc = [torch.empty(L.sf_atom_bytes(m, k), dtype=torch.uint8, device=dev) for _ in range(layers)]
  la = [torch.empty(m, rd, dtype=torch.bfloat16, device=dev) for _ in range(layers)]
  outs = [torch.empty(m, n, dtype=torch.bfloat16, device=dev) for _ in range(layers)]

  def quant_fn(qcfg):
    part, cnt = quant_scratch(m, k, rank, qcfg.get("workers"), dev)
    kern = quantize_w4a4(m, k, rank, rd, True, **qcfg)
    return lambda i: kern(ptr(xs[i]), ptr(rs), ptr(pdt), ptr(qa[i]), ptr(asc[i]), ptr(la[i]),
                          ptr(part), ptr(cnt))

  def gemm_fn(gcfg):
    kern = gemm_w4a4_fp4(m, n, k, rp, rank, True, True, **gcfg)
    return lambda i: kern(ptr(qa[i]), ptr(asc[i]), ptr(qw[i]), ptr(ws[i]), ptr(la[i]),
                          ptr(lu[i]) if rank else 0, ptr(sc), ptr(bias), ptr(outs[i]))

  def e2e(qf, gf):
    state = {"i": 0}

    def run():
      i = state["i"] % layers
      state["i"] += 1
      qf(i)
      gf(i)

    return run

  calls = 3 * layers
  t0 = time.time()
  q_default = _tuning.default_quant_config(m, k, rank)
  g_default = _tuning.default_gemm_config(m, n, k, rank)
  qcands = {json.dumps(q_default, sort_keys=True): q_default}
  for c in quant_candidates():
    qcands.setdefault(json.dumps(c, sort_keys=True), c)
  gcands = {json.dumps(g_default, sort_keys=True): g_default}
  for c in gemm_candidates(m, n, k):
    gcands.setdefault(json.dumps(c, sort_keys=True), c)
  # Coordinate descent on the end-to-end time: producer (default GEMM), GEMM (best producer),
  # producer again (best GEMM). The producer's cache policies decide what the GEMM finds in L2.
  gf = gemm_fn(g_default)
  t_q = _median_times({key: e2e(quant_fn(c), gf) for key, c in qcands.items()}, calls, trials)
  qf = quant_fn(qcands[min(t_q, key=t_q.get)])
  t_g = _median_times({key: e2e(qf, gemm_fn(c)) for key, c in gcands.items()}, calls, trials)
  best_g_key = min(t_g, key=t_g.get)
  best_g = gcands[best_g_key]
  gf = gemm_fn(best_g)
  t_q = _median_times({key: e2e(quant_fn(c), gf) for key, c in qcands.items()}, calls, trials)
  best_q_key = min(t_q, key=t_q.get)
  print(f"\n## {m}x{n}x{k} r{rank}  ({time.time() - t0:.0f} s)")
  for key, v in sorted(t_g.items(), key=lambda kv: kv[1])[:6]:
    print(f"  e2e {v:8.1f} us  gemm {key}")
  print(f"  default gemm: {t_g[json.dumps(g_default, sort_keys=True)]:.1f} us")
  for key, v in sorted(t_q.items(), key=lambda kv: kv[1])[:4]:
    print(f"  e2e {v:8.1f} us  quant {key}")
  return ({
    _tuning.config_key("gemm", n, k, rank, m): {
      "config": best_g,
      "e2e_us": t_g[best_g_key],
      "default_e2e_us": t_g[json.dumps(g_default, sort_keys=True)],
    },
    _tuning.config_key("quant", 0, k, rank, m): {
      "config": qcands[best_q_key],
      "e2e_us": t_q[best_q_key],
      "default_e2e_us": t_q[json.dumps(q_default, sort_keys=True)],
    },
  })


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--shape", action="append", required=True, help="MxNxK, repeatable")
  parser.add_argument("--rank", action="append", type=int, default=None)
  parser.add_argument("--layers", type=int, default=4)
  parser.add_argument("--trials", type=int, default=5)
  parser.add_argument("--out", type=str, default=str(CONFIG_FILE))
  args = parser.parse_args()
  torch.set_grad_enabled(False)
  busy = other_gpu_processes()
  if busy:
    print(f"warning: other GPU processes {busy} may disturb the measurements")
  out = Path(args.out)
  data = json.loads(out.read_text()) if out.is_file() else {}
  configs = data.get("configs", {})
  results = data.get("results", {})
  for shape in args.shape:
    m, n, k = (int(v) for v in shape.lower().split("x"))
    for rank in args.rank or [32]:
      res = tune_shape(m, n, k, rank, args.layers, args.trials)
      for key, val in res.items():
        configs[key] = val["config"]
        results[key] = {kk: vv for kk, vv in val.items() if kk != "config"}
  data = {
    "device": torch.cuda.get_device_name(),
    "sms": torch.cuda.get_device_properties(0).multi_processor_count,
    "note": "written by tools/tilelang/autotune_svdq_thor.py (end-to-end quantize + GEMM timing)",
    "configs": dict(sorted(configs.items())),
    "results": dict(sorted(results.items())),
  }
  out.parent.mkdir(parents=True, exist_ok=True)
  out.write_text(json.dumps(data, indent=2) + "\n")
  print(f"\nwrote {out}")


if __name__ == "__main__":
  main()
