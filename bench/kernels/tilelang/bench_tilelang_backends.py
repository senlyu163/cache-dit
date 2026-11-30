"""TileLang CUDA backend vs CuTeDSL backend on the SVDQ W4A4 NVFP4 kernels (Jetson Thor).

Both backends compile the *same* TileLang programs (``make_quantize_w4a4`` / ``make_gemm_w4a4_fp4``
with the tuned Thor configs): TileLang lowers them with one shared pipeline, then the CUDA backend
emits CUDA C++ (nvcc) and the CuTeDSL backend emits CuTe DSL Python (MLIR -> NVVM). The inline
helpers come from ``_ptx.py`` (CUDA) and ``_cutedsl.py`` (CuTeDSL, same PTX).

For every shape the script checks that both backends produce bit-identical outputs, then times
quantization, GEMM and quantize + GEMM: ``--layers`` independent layers (own weights, inputs and
outputs) cycled through so nothing stays L2 resident, one CUDA graph per row, graphs replayed
round-robin, median per call.

The CuTeDSL backend needs ``nvidia-cutlass-dsl >= 4.7`` (TileLang's requirement), e.g.::

  pip install --no-deps --target .tmp/cutedsl48 nvidia-cutlass-dsl==4.8.1 \\
      nvidia-cutlass-dsl-libs-base==4.8.1 nvidia-cutlass-dsl-libs-core==4.8.1 \\
      nvidia-cutlass-dsl-libs-cu13==4.8.1
  PYTHONPATH=.tmp/cutedsl48/nvidia_cutlass_dsl/dsl_packages:.tmp/cutedsl48:src \\
      python bench/kernels/tilelang/bench_tilelang_backends.py --json .tmp/backends.json

``--no-cache`` disables TileLang's kernel cache so the reported compile times are cold.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

DEFAULT_SHAPES = (
  "1024x3072x3072",
  "4096x3072x3072",
  "4096x9216x3072",
  "4096x12288x3072",
  "4096x3072x12288",
  "4608x3072x3072",
)


def _time_rows(fns: dict, calls: int, trials: int) -> dict:
  graphs = {}
  for name, fn in fns.items():
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
      fn()
      fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
      for _ in range(calls):
        fn()
    graphs[name] = g
  for g in graphs.values():
    g.replay()
  torch.cuda.synchronize()
  samples = {name: [] for name in graphs}
  start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
  for _ in range(trials):
    for name, g in graphs.items():
      start.record()
      g.replay()
      end.record()
      end.synchronize()
      samples[name].append(start.elapsed_time(end) * 1000.0 / calls)
  return {name: statistics.median(v) for name, v in samples.items()}


class _Cycle:

  def __init__(self, n: int):
    self.n, self.i = n, 0

  def wrap(self, fn):

    def run():
      i = self.i % self.n
      self.i += 1
      fn(i)

    return run


def bench_shape(m: int, n: int, k: int, rank: int, args) -> dict:
  from cache_dit.kernels._tilelang import _layouts as L
  from cache_dit.kernels._tilelang._compile import num_sms, ptr
  from cache_dit.kernels._tilelang._cutedsl import compile_prim_cutedsl
  from cache_dit.kernels._tilelang._tuning import gemm_config, quant_config
  from cache_dit.kernels._tilelang.svdq import _rcp_smooth
  from cache_dit.kernels._tilelang.svdq_nvfp4 import gemm_w4a4_fp4, make_gemm_w4a4_fp4
  from cache_dit.kernels._tilelang.svdq_quant import (make_quantize_w4a4, quant_scratch,
                                                      quantize_w4a4, unit_partition)

  nl = args.layers
  rp = L.rank_pad(rank)
  rd = max(rp, 64)
  qcfg = quant_config(m, k, rank)
  gcfg = gemm_config(m, n, k, rank)
  res = {"shape": f"{m}x{n}x{k}", "rank": rank, "quant_config": qcfg, "gemm_config": gcfg}

  # ---- compile both backends from the same PrimFuncs ------------------------------------------
  t0 = time.time()
  kq_c = quantize_w4a4(m, k, rank, rd, True, **qcfg)
  kg_c = gemm_w4a4_fp4(m, n, k, rp, rank, True, True, **gcfg)
  t_cuda = time.time() - t0
  _, _, maxc = unit_partition(m, k, qcfg.get("workers") or num_sms())
  t0 = time.time()
  kq_d = compile_prim_cutedsl(make_quantize_w4a4(m, k, rank, rd, smooth=True, maxc=maxc, **qcfg),
                              "quant",
                              pdl_launch=not args.no_pdl,
                              remote_arrive_cta_scope=not args.cluster_arrive)
  kg_d = compile_prim_cutedsl(make_gemm_w4a4_fp4(m,
                                                 n,
                                                 k,
                                                 rp,
                                                 rank=rank,
                                                 has_scale=True,
                                                 has_bias=True,
                                                 **gcfg),
                              "gemm",
                              pdl_launch=not args.no_pdl,
                              remote_arrive_cta_scope=not args.cluster_arrive)
  t_dsl = time.time() - t0

  # ---- operands (values do not affect timing; outputs are compared bit for bit) -----------------
  g = torch.Generator().manual_seed(0)
  dev = "cuda"
  m_pad = L.ceil_div(m, 128) * 128
  xs = [torch.randn(m, k, generator=g).to(torch.bfloat16).to(dev) for _ in range(nl)]
  rs = _rcp_smooth((torch.rand(k, generator=g) + 0.5).to(torch.bfloat16).to(dev))
  pdt = (torch.randn(rank, k, generator=g) * 0.05).to(torch.bfloat16).to(dev)
  tile = L.tile_codes if L.codes_tiled(k) else (lambda c: c)
  qw = [
    tile(torch.randint(0, 256, (n, k // 2), generator=g, dtype=torch.uint8)).to(dev)
    for _ in range(nl)
  ]
  wsf = [
    L.pack_sf_atoms((torch.rand(n, k // 16, generator=g) + 0.5).to(torch.float8_e4m3fn)).to(dev)
    for _ in range(nl)
  ]
  lu = [(torch.randn(n, rp, generator=g) * 0.1).to(torch.bfloat16).to(dev) for _ in range(nl)]
  sc = (torch.rand(n, generator=g) + 0.5).to(dev)
  bias = torch.randn(n, generator=g).to(torch.bfloat16).to(dev)

  def buffers():
    return dict(
      qa=[torch.zeros(m_pad, k // 2, dtype=torch.uint8, device=dev) for _ in range(nl)],
      asf=[torch.zeros(L.sf_atom_bytes(m, k), dtype=torch.uint8, device=dev) for _ in range(nl)],
      la=[torch.zeros(m, rd, dtype=torch.bfloat16, device=dev) for _ in range(nl)],
      out=[torch.zeros(m, n, dtype=torch.bfloat16, device=dev) for _ in range(nl)])

  bc, bd = buffers(), buffers()
  part_c, cnt_c = quant_scratch(m, k, rank, qcfg.get("workers"), dev)
  part_d, cnt_d = torch.empty_like(part_c), torch.zeros_like(cnt_c)

  def quant_cuda(i):
    kq_c(ptr(xs[i]), ptr(rs), ptr(pdt), ptr(bc["qa"][i]), ptr(bc["asf"][i]), ptr(bc["la"][i]),
         ptr(part_c), ptr(cnt_c))

  def gemm_cuda(i):
    kg_c(ptr(bc["qa"][i]), ptr(bc["asf"][i]), ptr(qw[i]), ptr(wsf[i]), ptr(bc["la"][i]), ptr(lu[i]),
         ptr(sc), ptr(bias), ptr(bc["out"][i]))

  def quant_dsl(i):
    kq_d(xs[i], rs, pdt, bd["qa"][i], bd["asf"][i].view(torch.uint32), bd["la"][i], part_d, cnt_d)

  def gemm_dsl(i, b=bd):
    kg_d(b["qa"][i], b["asf"][i].view(torch.uint32), qw[i], wsf[i].view(torch.uint32), b["la"][i],
         lu[i], sc, bias, b["out"][i])

  t0 = time.time()
  for i in range(nl):
    quant_cuda(i)
    gemm_cuda(i)
  torch.cuda.synchronize()
  t_cuda_first = time.time() - t0
  t0 = time.time()
  for i in range(nl):
    quant_dsl(i)
    gemm_dsl(i)
  torch.cuda.synchronize()
  t_dsl_first = time.time() - t0  # includes the CuTeDSL cubin build (first launch)
  res["compile_s"] = {"cuda": t_cuda + t_cuda_first, "cutedsl": t_dsl + t_dsl_first}
  same = {
    name: all(torch.equal(a, b) for a, b in zip(bc[name], bd[name]))
    for name in ("qa", "asf", "la", "out")
  }
  res["bit_identical"] = same

  rows = {
    "quant/cuda": _Cycle(nl).wrap(quant_cuda),
    "quant/cutedsl": _Cycle(nl).wrap(quant_dsl),
    "gemm/cuda": _Cycle(nl).wrap(gemm_cuda),
    "gemm/cutedsl": _Cycle(nl).wrap(gemm_dsl),
    "e2e/cuda": _Cycle(nl).wrap(lambda i: (quant_cuda(i), gemm_cuda(i))),
    "e2e/cutedsl": _Cycle(nl).wrap(lambda i: (quant_dsl(i), gemm_dsl(i))),
    # per-kernel best of the isolated timings: CUDA producer + CuTeDSL GEMM on its outputs
    "e2e/mixed": _Cycle(nl).wrap(lambda i: (quant_cuda(i), gemm_dsl(i, bc))),
  }
  res["us"] = _time_rows(rows, nl * args.reps, args.trials)
  return res


def _print(r: dict) -> None:
  us = r["us"]
  print(f"\n### {r['shape']} rank={r['rank']}  bit-identical: "
        f"{all(r['bit_identical'].values())} {r['bit_identical']}")
  print("| kernel | CUDA us | CuTeDSL us | CuTeDSL / CUDA |")
  print("|---|---:|---:|---:|")
  for kind in ("quant", "gemm", "e2e"):
    c, d = us[f"{kind}/cuda"], us[f"{kind}/cutedsl"]
    print(f"| {kind} | {c:.1f} | {d:.1f} | {d / c:.3f} |")
  print(f"| e2e, CUDA quant + CuTeDSL gemm | {us['e2e/cuda']:.1f} | {us['e2e/mixed']:.1f} | "
        f"{us['e2e/mixed'] / us['e2e/cuda']:.3f} |")
  cs = r["compile_s"]
  print(f"compile + first launch: CUDA {cs['cuda']:.1f} s, CuTeDSL {cs['cutedsl']:.1f} s",
        flush=True)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--shape", action="append", default=None, help="MxNxK, repeatable")
  parser.add_argument("--rank", type=int, default=32)
  parser.add_argument("--layers", type=int, default=4)
  parser.add_argument("--reps", type=int, default=3)
  parser.add_argument("--trials", type=int, default=7)
  parser.add_argument("--no-cache", action="store_true", help="cold compiles (no TileLang cache)")
  parser.add_argument(
    "--cluster-arrive",
    action="store_true",
    help="CuTe DSL default cluster-scope peer-CTA mbarrier arrive (slow 2-CTA GEMM)")
  parser.add_argument("--no-pdl",
                      action="store_true",
                      help="CuTeDSL launcher default (no PDL attribute on non-clustered kernels)")
  parser.add_argument("--json", type=str, default=None)
  args = parser.parse_args()
  if args.no_cache:
    os.environ["TILELANG_DISABLE_CACHE"] = "1"
  torch.set_grad_enabled(False)
  import importlib.metadata as md

  results = []
  for shape in args.shape or DEFAULT_SHAPES:
    m, n, k = (int(v) for v in shape.lower().split("x"))
    r = bench_shape(m, n, k, args.rank, args)
    results.append(r)
    _print(r)
  if args.json:
    meta = {
      "device": torch.cuda.get_device_name(),
      "nvidia-cutlass-dsl": md.version("nvidia-cutlass-dsl"),
      "no_cache": args.no_cache,
    }
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps({"meta": meta, "results": results}, indent=2))
    print(f"\nwrote {args.json}")


if __name__ == "__main__":
  main()
