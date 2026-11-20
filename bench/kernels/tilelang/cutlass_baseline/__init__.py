"""JIT loader of the CUTLASS SM100 NVFP4 baseline (``cutlass_nvfp4_svdq.cu``) for Jetson Thor.

Benchmark-only: compiles the bundled CUTLASS 4.6.1 block-scaled tcgen05 GEMM for ``sm_110a`` with
``torch.utils.cpp_extension.load`` (first build takes a few minutes; cached under
``build/jit_cutlass_nvfp4``).

``svdq_cutlass_gemm`` composes the SVDQ contract the way a CUTLASS user would without a custom
kernel: a cuBLAS BF16 GEMM for the LoRA-up term ``C = D @ L1^T``, then the CUTLASS NVFP4 GEMM with an
EVT epilogue ``out = wcscales[n] * acc + C + bias[n]``.
"""

from __future__ import annotations

import functools
import os
from pathlib import Path

import torch

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[3]


@functools.lru_cache(maxsize=1)
def load():
  """Build (once) and import the extension."""

  from torch.utils.cpp_extension import load as _load

  os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "11.0")
  build = _ROOT / "build" / "jit_cutlass_nvfp4"
  build.mkdir(parents=True, exist_ok=True)
  cutlass = _ROOT / "csrc" / "third_party" / "cutlass"
  return _load(
    name="svdq_cutlass_nvfp4_sm110",
    sources=[str(_HERE / "cutlass_nvfp4_svdq.cu")],
    extra_include_paths=[str(cutlass / "include"), str(cutlass / "tools" / "util" / "include")],
    extra_cuda_cflags=[
      "-O3",
      "-std=c++17",
      "--expt-relaxed-constexpr",
      "--expt-extended-lambda",
      "-DNDEBUG",
      "-gencode",
      "arch=compute_110a,code=sm_110a",
      "--threads=4",
    ],
    build_directory=str(build),
    verbose=False,
  )


def num_variants() -> int:
  return load().num_variants()


def variant_name(idx: int) -> str:
  return load().variant_name(idx)


def cutlass_nvfp4_gemm(a: torch.Tensor,
                       sfa: torch.Tensor,
                       b: torch.Tensor,
                       sfb: torch.Tensor,
                       out: torch.Tensor,
                       variant: int = 0,
                       swizzle: int = 1) -> torch.Tensor:
  """Plain NVFP4 GEMM ``out = A @ B^T`` (BF16), operands in the TileLang / CuTe formats."""

  load().gemm(variant, False, a, sfa, b, sfb, out, None, None, None, 1.0, 0.0, swizzle)
  return out


def svdq_cutlass_gemm(a: torch.Tensor,
                      sfa: torch.Tensor,
                      b: torch.Tensor,
                      sfb: torch.Tensor,
                      lora_act: torch.Tensor | None,
                      lora_up: torch.Tensor | None,
                      wcscales: torch.Tensor | None,
                      bias: torch.Tensor | None,
                      out: torch.Tensor,
                      lora_out: torch.Tensor | None = None,
                      variant: int = 0,
                      swizzle: int = 1) -> torch.Tensor:
  """SVDQ NVFP4 GEMM via CUTLASS: cuBLAS LoRA-up GEMM + CUTLASS GEMM with a fused EVT epilogue.

  :param lora_act: LoRA-down activations ``[M, R]`` (BF16).
  :param lora_up: LoRA-up weight ``[N, R]`` (BF16), *not* folded.
  :param wcscales: fp32 per-channel scales ``[N]`` (``alpha * wcscales``) or ``None``.
  :param bias: BF16 bias ``[N]`` or ``None``.
  :param lora_out: Optional preallocated ``[M, N]`` BF16 buffer for the LoRA-up term.
  """

  ext = load()
  c = None
  if lora_act is not None and lora_up is not None:
    c = torch.matmul(lora_act, lora_up.T, out=lora_out) if lora_out is not None else lora_act @ lora_up.T
  ext.gemm(variant, True, a, sfa, b, sfb, out, c, wcscales, bias, 1.0, 1.0 if c is not None else 0.0,
           swizzle)
  return out
