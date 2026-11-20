"""Build ``cache_dit._C_svdquant`` in place without ``setup.py`` (JIT via torch cpp_extension).

The TileLang SVDQuant work on Jetson Thor (sm_110) needs the native INT4 kernels as a baseline,
but ``setup.py`` requires ``setuptools-scm`` and normalizes ``110`` without the ``a`` suffix.
This helper mirrors the compile flags of ``setup.py:_get_svdquant_extension`` for an explicit
SM target, builds the extension with ``torch.utils.cpp_extension.load`` and copies the shared
library to ``src/cache_dit/_C_svdquant.so`` (``*.so`` is git-ignored).

On sm_110 only the native INT4 path is functional: the NVFP4 native/CuTe kernels are SM120-only
and compile to trap stubs.

Usage::

  PYTHONPATH=src python bench/kernels/tilelang/build_native_svdq_ext.py --arch 110
"""

from __future__ import annotations

import argparse
import os
import shutil
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[3]

# Keep in sync with setup.py:_required_svdquant_sources().
SVDQ_SOURCES = [
  "csrc/kernels/svdq/pybind.cpp",
  "csrc/kernels/svdq/torch.cpp",
  "csrc/kernels/svdq/native/int4/gemm_w4a4_v2.cu",
  "csrc/kernels/svdq/native/int4/gemm_w4a4_v2_i4_s1.cu",
  "csrc/kernels/svdq/native/int4/gemm_w4a4_v2_i4_s2.cu",
  "csrc/kernels/svdq/native/int4/gemm_w4a4_v2_i4_s3.cu",
  "csrc/kernels/svdq/native/core/gemm_w4a4.cu",
  "csrc/kernels/svdq/native/int4/gemm_w4a4_i4.cu",
  "csrc/kernels/svdq/native/fp4/gemm_w4a4_f4.cu",
  "csrc/kernels/svdq/cute/fp4/gemm_w4a4.cu",
  "csrc/kernels/svdq/cute/fp4/quantize_w4a4.cu",
]


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--arch", default="110", help="SM target, e.g. 110 or 110a")
  parser.add_argument("--threads", type=int, default=4, help="nvcc --threads value")
  parser.add_argument("--build-dir", default=str(ROOT_DIR / "build" / "jit_svdq"))
  args = parser.parse_args()

  from torch.utils.cpp_extension import load

  build_dir = Path(args.build_dir) / f"sm{args.arch}"
  build_dir.mkdir(parents=True, exist_ok=True)
  common = ["-DENABLE_BF16=1", "-DBUILD_CACHE_DIT_SVDQUANT=1", "-O3", "-std=c++20"]
  nvcc_flags = common + [
    "-Xcudafe",
    "--diag_suppress=20208",
    "-U__CUDA_NO_HALF_OPERATORS__",
    "-U__CUDA_NO_HALF_CONVERSIONS__",
    "-U__CUDA_NO_HALF2_OPERATORS__",
    "-U__CUDA_NO_HALF2_CONVERSIONS__",
    "-U__CUDA_NO_BFLOAT16_OPERATORS__",
    "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
    "-U__CUDA_NO_BFLOAT162_OPERATORS__",
    "-U__CUDA_NO_BFLOAT162_CONVERSIONS__",
    f"--threads={args.threads}",
    "--use_fast_math",
    "--expt-relaxed-constexpr",
    "--expt-extended-lambda",
    "--ptxas-options=--allow-expensive-optimizations=true",
    "--generate-line-info",
    "-gencode",
    f"arch=compute_{args.arch},code=sm_{args.arch}",
  ]
  # torch would otherwise append its own -gencode list for every visible architecture.
  base = args.arch.rstrip("a")
  os.environ["TORCH_CUDA_ARCH_LIST"] = f"{base[:-1]}.{base[-1]}"
  t0 = time.time()
  # torch names objects by source basename and two sources are called gemm_w4a4.cu, so every
  # source is compiled through a uniquely named wrapper that includes it by absolute path
  # (quoted includes inside it still resolve relative to the original file).
  wrap_dir = build_dir / "wrapped_sources"
  wrap_dir.mkdir(parents=True, exist_ok=True)
  sources = []
  for rel in SVDQ_SOURCES:
    wrapper = wrap_dir / rel.replace("/", "__")
    text = f'#include "{ROOT_DIR / rel}"\n'
    if not wrapper.exists() or wrapper.read_text() != text:
      wrapper.write_text(text)
    sources.append(str(wrapper))
  module = load(
    name="_C_svdquant",
    sources=sources,
    extra_include_paths=[
      str(ROOT_DIR / "csrc" / "kernels"),
      str(ROOT_DIR / "csrc" / "kernels" / "svdq"),
      str(ROOT_DIR / "csrc" / "third_party" / "spdlog" / "include"),
      str(ROOT_DIR / "csrc" / "third_party" / "cutlass" / "include"),
    ],
    extra_cflags=common + ["-fvisibility=hidden"],
    extra_cuda_cflags=nvcc_flags,
    build_directory=str(build_dir),
    verbose=True,
  )
  so_path = Path(module.__file__)
  dst = ROOT_DIR / "src" / "cache_dit" / "_C_svdquant.so"
  shutil.copy2(so_path, dst)
  print(f"[build_native_svdq_ext] built {so_path} in {time.time() - t0:.0f}s -> {dst}")


if __name__ == "__main__":
  main()
