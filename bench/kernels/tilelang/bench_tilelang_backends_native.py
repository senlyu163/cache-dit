"""TileLang CUDA backend vs CuTeDSL backend on TileLang-native tcgen05 kernels (Jetson Thor).

Runs the persistent warp-specialized BF16 tcgen05 GEMMs of TileLang's examples (1-CTA and 2-CTA
``cta_group::2``) and a TMA copy kernel, compiled once per backend from the same TileLang program.

Usage (CuTeDSL needs nvidia-cutlass-dsl >= 4.7 on PYTHONPATH, see bench_tilelang_backends.py)::

  TILELANG_DEFAULT_TARGET=cuda    python bench/kernels/tilelang/bench_tilelang_backends_native.py
  TILELANG_DEFAULT_TARGET=cutedsl python bench/kernels/tilelang/bench_tilelang_backends_native.py
  # CuTe DSL default peer-CTA arrive (cluster-scope release): the 2-CTA rows slow down ~30 %
  CUTEDSL_CLUSTER_ARRIVE=1 TILELANG_DEFAULT_TARGET=cutedsl python ...
"""
import os
import statistics
import sys

import torch

sys.path.insert(
  0,
  os.environ.get("TILELANG_EXAMPLES", "/root/data/devel/gh/tilelang/examples") + "/gemm_tcgen05")


def _time(fn, iters=20, trials=7):
  for _ in range(3):
    fn()
  torch.cuda.synchronize()
  s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
  out = []
  for _ in range(trials):
    s.record()
    for _ in range(iters):
      fn()
    e.record()
    e.synchronize()
    out.append(s.elapsed_time(e) * 1000 / iters)
  return statistics.median(out)


def main():
  import tilelang.language as T
  import gemm_tcgen5mma_ws_persistent as g

  backend = os.environ.get("TILELANG_DEFAULT_TARGET", "cuda")
  if backend == "cutedsl":
    from cache_dit.kernels._tilelang._cutedsl import apply_thor_compat

    # CUTEDSL_CLUSTER_ARRIVE=1 keeps the CuTe DSL default (cluster-scope release) for peer-CTA
    # mbarrier arrives, which costs the 2-CTA GEMM ~30 %.
    apply_thor_compat(remote_arrive_cta_scope=os.environ.get("CUTEDSL_CLUSTER_ARRIVE") != "1")
  torch.manual_seed(0)
  rows = []
  for (m, n, k) in ((4096, 4096, 4096), (4096, 3072, 3072)):
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(k, n, device="cuda", dtype=torch.bfloat16)
    ref = (a.float() @ b.float()).to(torch.bfloat16)
    for name, fn, stages in (("bf16-gemm-1cta", g.gemm_persistent, 4), ("bf16-gemm-2cta",
                                                                        g.gemm_persistent_2cta, 6)):
      kw = dict(block_M=128,
                block_N=256,
                store_block_N=64,
                block_K=64,
                in_dtype=T.bfloat16,
                out_dtype=T.bfloat16,
                accum_dtype=T.float,
                num_stages=stages,
                group_size=2,
                use_tma_store=True)
      c = fn(a, b, **kw)
      err = ((c.float() - ref.float()).norm() / ref.float().norm()).item()
      us = _time(lambda: fn(a, b, **kw))
      rows.append((name, f"{m}x{n}x{k}", us, 2 * m * n * k / us / 1e6, err))
  for name, shape, us, tf, err in rows:
    print(f"{backend:8s} {name:16s} {shape:16s} {us:9.1f} us {tf:7.1f} TFLOPS  rel_err {err:.1e}")


if __name__ == "__main__":
  main()
