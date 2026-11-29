"""JIT build of the project's hand-written CuTe NVFP4 SVDQ producer for Jetson Thor (benchmark only).

``csrc/kernels/svdq/cute/fp4/quantize`` targets SM120 and guards its device code with
``__CUDA_ARCH__ >= 1200``. Its instructions (SM80 ``mma.sync`` BF16, ``cp.async``, ``ldmatrix``,
``cvt.rn.satfinite.{e2m1x2,e4m3x2}``, ``red.global.add``) all exist on sm_110a, so this loader copies
the sources into the build directory, relaxes that guard to ``>= 1000`` (nothing else changes) and
compiles them with ``torch.utils.cpp_extension.load``. The first build takes several minutes and
is cached under ``build/jit_cute_quant_sm110``.

The producer writes the native SM120 MMA-fragment activation pack (consumed only by the SM120
CuTe GEMM, which does not run on Thor), so this baseline is used for timing the quantization step
(the work is identical: one pass over ``x`` with smoothing, NVFP4 quantization and LoRA-down).
"""

from __future__ import annotations

import functools
import os
import shutil
from pathlib import Path

import torch

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[3]
_SRC = _ROOT / "csrc" / "kernels" / "svdq"
_QUANT_FILES = ("quantize.h", "quantize_glu.cuh", "quantize_impl.cuh", "quantize_uni.cu",
                "quantize_r32.cu", "quantize_r64.cu", "quantize_r128.cu")


def _patched_sources(build: Path) -> list[str]:
  dst = build / "src"
  dst.mkdir(parents=True, exist_ok=True)
  out = []
  for name in _QUANT_FILES:
    text = (_SRC / "cute" / "fp4" / "quantize" / name).read_text()
    text = text.replace("__CUDA_ARCH__ >= 1200", "__CUDA_ARCH__ >= 1000")
    path = dst / name
    if not path.exists() or path.read_text() != text:
      path.write_text(text)
    if name.endswith(".cu"):
      out.append(str(path))
  binding = dst / "cute_quantize_binding.cpp"
  shutil.copy2(_HERE / "cute_quantize_binding.cpp", binding)
  torch_cpp = dst / "svdq_torch.cpp"
  shutil.copy2(_SRC / "torch.cpp", torch_cpp)
  return out + [str(binding), str(torch_cpp)]


@functools.lru_cache(maxsize=1)
def load():
  """Build (once) and import the extension."""

  from torch.utils.cpp_extension import load as _load

  os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "11.0")
  build = _ROOT / "build" / "jit_cute_quant_sm110"
  build.mkdir(parents=True, exist_ok=True)
  sources = _patched_sources(build)
  incs = [
    build / "src", _SRC, _ROOT / "csrc" / "kernels",
    _ROOT / "csrc" / "third_party" / "cutlass" / "include",
    _ROOT / "csrc" / "third_party" / "spdlog" / "include"
  ]
  common = ["-O3", "-std=c++20", "-DENABLE_BF16=1", "-DBUILD_CACHE_DIT_SVDQUANT=1"]
  return _load(
    name="svdq_cute_quant_sm110",
    sources=sources,
    extra_include_paths=[str(p) for p in incs],
    extra_cflags=common,
    extra_cuda_cflags=common + [
      "--use_fast_math", "--expt-relaxed-constexpr", "--expt-extended-lambda", "-Xcudafe",
      "--diag_suppress=20208", "-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF_CONVERSIONS__",
      "-U__CUDA_NO_BFLOAT16_OPERATORS__", "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
      "-U__CUDA_NO_BFLOAT162_OPERATORS__", "-U__CUDA_NO_BFLOAT162_CONVERSIONS__", "-gencode",
      "arch=compute_110a,code=sm_110a", "--threads=4"
    ],
    extra_ldflags=["-lcublas"],
    build_directory=str(build),
    verbose=False,
  )


def cute_quantize(x: torch.Tensor, smooth: torch.Tensor, lora_down: torch.Tensor | None,
                  out: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]) -> None:
  """Run the CuTe producer on ``x [M, K]`` (``M % 256 == 0``) into preallocated buffers.

  :param smooth: BF16 ``[K]`` smoothing vector.
  :param lora_down: Row-major BF16 ``[K, R]`` LoRA-down factor (or ``None``).
  :param out: ``(output int8 [M, K/2], ascales fp8 [M * K / 16], lora_act bf16 [M, R] or None)``.
  """

  rank = 0 if lora_down is None else lora_down.shape[1]
  load().quantize(x, out[0], out[1], lora_down, out[2], smooth, [1.0] * (rank // 16))


def alloc_outputs(m: int, k: int, rank: int, device="cuda"):
  """Output buffers of :func:`cute_quantize` (native SM120 pack sizes)."""

  return (torch.empty(m, k // 2, dtype=torch.int8, device=device),
          torch.empty(m * k // 16, dtype=torch.float8_e4m3fn, device=device),
          torch.empty(m, rank, dtype=torch.bfloat16, device=device) if rank else None)
