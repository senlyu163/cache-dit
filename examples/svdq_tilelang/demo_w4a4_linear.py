"""Demo: SVDQuant W4A4 (NVFP4 / INT4) with the TileLang tcgen05 kernels on Jetson Thor.

1. Post-training-quantize a BF16 ``nn.Linear`` with cache-dit's SVDQ quantizer (smoothing + low-rank
   branch + 4-bit residual).
2. Run it through ``SVDQW4A4Linear(runtime_kernel="tilelang")`` -- the module API used by
   cache-dit pipelines (``QuantizeConfig(svdq_kwargs={"runtime_kernel": "tilelang"})`` /
   ``--svdq-runtime tilelang``).
3. Use the kernel-level API directly (weight pack, activation producer, fused GEMM) and capture
   it in a CUDA graph.

Usage::

  PYTHONPATH=src python examples/svdq_tilelang/demo_w4a4_linear.py [--tokens 4096] [--dim 3072]
"""

from __future__ import annotations

import argparse
import time

import torch
import torch.nn as nn
import torch.nn.functional as F


def timed(fn, iters: int = 20) -> float:
  for _ in range(3):
    fn()
  torch.cuda.synchronize()
  start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
  start.record()
  for _ in range(iters):
    fn()
  end.record()
  torch.cuda.synchronize()
  return start.elapsed_time(end) * 1000.0 / iters


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
  a, b = a.float(), b.float()
  return ((a - b).norm() / b.norm()).item()


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--tokens", type=int, default=4096)
  parser.add_argument("--dim", type=int, default=3072)
  parser.add_argument("--out-dim", type=int, default=3072)
  parser.add_argument("--rank", type=int, default=32)
  args = parser.parse_args()

  from cache_dit.kernels._tilelang import is_tilelang_available
  from cache_dit.kernels._tilelang import svdq as tl_svdq
  from cache_dit.quantization.svdquant import SVDQW4A4Linear, quantize_linear_svdq_w4a4

  assert is_tilelang_available(), "needs tilelang and an SM100-family GPU (e.g. Jetson Thor)"
  dev = "cuda"
  torch.manual_seed(0)
  lin = nn.Linear(args.dim, args.out_dim, bias=True).to(dev, torch.bfloat16)
  calib = torch.randn(512, args.dim, device=dev, dtype=torch.bfloat16)
  x = torch.randn(args.tokens, args.dim, device=dev, dtype=torch.bfloat16)
  with torch.no_grad():
    y_bf16 = lin(x)
  t_bf16 = timed(lambda: F.linear(x, lin.weight, lin.bias))
  print(f"{torch.cuda.get_device_name()}  x=[{args.tokens}, {args.dim}] -> {args.out_dim}, "
        f"rank {args.rank}")
  print(f"  BF16 F.linear                         : {t_bf16:8.1f} us")

  for precision in ("nvfp4", "int4"):
    # ---- 1. PTQ (offline, once) ------------------------------------------------------------
    t0 = time.time()
    state = quantize_linear_svdq_w4a4(lin,
                                      calib,
                                      rank=args.rank,
                                      precision=precision,
                                      torch_dtype=torch.bfloat16,
                                      device=dev,
                                      return_state_dict=True)
    # ---- 2. module API ---------------------------------------------------------------------
    layer = SVDQW4A4Linear(args.dim,
                           args.out_dim,
                           rank=args.rank,
                           bias=True,
                           precision=precision,
                           runtime_kernel="tilelang",
                           torch_dtype=torch.bfloat16,
                           device=dev)
    layer.load_state_dict(state)  # builds the TileLang weight pack once
    with torch.no_grad():
      y = layer(x)  # first call JIT-compiles the kernels (TileLang disk cache afterwards)
    t_mod = timed(lambda: layer(x))
    print(f"  SVDQ {precision:5s} TileLang (module)        : {t_mod:8.1f} us   "
          f"rel_l2 vs BF16 = {rel_l2(y, y_bf16):.4f}   (PTQ+compile {time.time() - t0:.1f}s)")

    # ---- 3. kernel-level API ---------------------------------------------------------------
    pack = layer._get_tilelang_pack()  # == tl_svdq.prepare_*_pack_from_native(...)
    qact, ascales, lora_act = tl_svdq.svdq_quantize_w4a4_tilelang(x, pack)
    out = tl_svdq.svdq_gemm_w4a4_tilelang(qact, ascales, lora_act, pack)
    assert torch.equal(out, y)
    t_q = timed(lambda: tl_svdq.svdq_quantize_w4a4_tilelang(x, pack))
    t_g = timed(lambda: tl_svdq.svdq_gemm_w4a4_tilelang(qact, ascales, lora_act, pack))
    print(f"      quantize (smooth + 4-bit + LoRA-down): {t_q:8.1f} us")
    print(f"      fused GEMM (W4A4 + LoRA-up + bias)   : {t_g:8.1f} us  "
          f"({2 * args.tokens * args.dim * args.out_dim / t_g / 1e6:.0f} TFLOPS)")

    # CUDA graph capture of the whole layer (kernels launch on the current stream).
    static_x = x.clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
      layer(static_x)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
      static_y = layer(static_x)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(static_y, y)
    print(f"      CUDA graph replay                    : {timed(graph.replay):8.1f} us")


if __name__ == "__main__":
  main()
