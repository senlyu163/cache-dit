"""Compile/launch helpers shared by the TileLang SVDQ kernel builders.

Kernels take raw ``T.ptr`` parameters and are compiled with TileLang's ``cython`` execution backend,
whose call path accepts plain Python ints for pointers plus an explicit ``stream=``. This keeps the
launch overhead small, lets the kernels run on the current PyTorch stream and makes them capturable
by CUDA graphs. Compilation happens once per (shape, config) key; TileLang's disk cache
(``TILELANG_CACHE_DIR``, default ``~/.tilelang/cache``) makes later processes cheap.

On Jetson Thor TileLang auto-detects ``sm_110a`` (architecture-specific target, required for tcgen05).
"""

from __future__ import annotations

import functools
import os
import threading

import torch

_LOCK = threading.Lock()

# Fast math is required to reproduce the producers' arithmetic (they are compiled with
# --use_fast_math); it also gives ex2/tanh approximations in epilogues.
DEFAULT_PASS_CONFIGS = {
  "tl.enable_fast_math": True,
  # The never-executed TMEM layout witness reads buffers nothing writes (by design).
  "tl.disable_buffer_init_check": True,
}


class TLKernel:
  """A compiled TileLang kernel launched with raw pointers on an explicit CUDA stream."""

  __slots__ = ("name", "kernel", "meta")

  def __init__(self, name: str, kernel, meta: dict | None = None) -> None:
    self.name = name
    self.kernel = kernel
    self.meta = meta or {}

  def __call__(self, *args, stream: int | None = None) -> None:
    if stream is None:
      # The raw-handle query costs ~0.1 us; ``torch.cuda.current_stream()`` builds a Python
      # stream object (~3.7 us on Thor), which was a large part of an eager launch.
      stream = torch._C._cuda_getCurrentRawStream(torch.cuda.current_device())
    self.kernel(*args, stream=int(stream), skip_tensor_validation=True)

  def launcher(self):
    """Low-overhead launch function ``f(*int_pointers)`` on the current stream.

    Calls the compiled library entry point directly (about 3 us per launch on Thor instead of
    about 9 us through the generic call path). Only for kernels whose parameters are all raw
    pointers, which holds for every SVDQ kernel; no argument validation is done.
    """

    import ctypes

    lib = self.kernel.adapter.lib
    nargs = len(self.kernel.adapter.prim_func.params)
    fn = ctypes.CFUNCTYPE(ctypes.c_int,
                          *([ctypes.c_void_p] * (nargs + 1)))(ctypes.cast(lib.call,
                                                                           ctypes.c_void_p).value)
    raw_stream = torch._C._cuda_getCurrentRawStream
    current_device = torch.cuda.current_device
    name = self.name

    def launch(*ptrs: int) -> None:
      if fn(*ptrs, raw_stream(current_device())) != 0:
        raise RuntimeError(f"{name}: {lib.get_last_error().decode()}")

    launch.nargs = nargs
    return launch

  @property
  def source(self) -> str:
    """CUDA source of the device kernel."""

    return self.kernel.get_kernel_source()

  def uses_tcgen05(self) -> bool:
    """Whether the generated device code contains tcgen05 instructions."""

    return "tcgen05" in self.source


def compile_prim(prim_func,
                 name: str,
                 *,
                 pass_configs: dict | None = None,
                 compile_flags: list[str] | None = None,
                 meta: dict | None = None) -> TLKernel:
  """Compile a TileLang PrimFunc for the current device (``sm_110a`` on Thor).

  :param prim_func: The ``T.prim_func`` to compile.
  :param name: Human-readable kernel name (used in logs and error messages).
  :param pass_configs: Extra TileLang pass configs merged over :data:`DEFAULT_PASS_CONFIGS`.
  :param compile_flags: Extra device compiler flags.
  :param meta: Free-form metadata stored on the returned kernel (shapes, config).
  :returns: The compiled kernel wrapper.
  """

  import tilelang

  cfg = dict(DEFAULT_PASS_CONFIGS)
  if pass_configs:
    cfg.update(pass_configs)
  flags = list(compile_flags or [])
  if os.environ.get("CACHE_DIT_TL_PTXAS_VERBOSE") == "1":
    flags.append("--ptxas-options=--verbose")
  with _LOCK:
    kernel = tilelang.compile(
      prim_func,
      out_idx=None,
      execution_backend="cython",
      target="cuda",
      pass_configs=cfg,
      compile_flags=flags or None,
    )
  return TLKernel(name, kernel, meta)


def cached_builder(fn):
  """``functools.lru_cache`` for kernel builders keyed by hashable shape/config arguments."""

  return functools.lru_cache(maxsize=None)(fn)


@functools.lru_cache(maxsize=None)
def num_sms(device_index: int | None = None) -> int:
  """Streaming multiprocessor count of the current (or given) CUDA device."""

  if device_index is None:
    device_index = torch.cuda.current_device()
  return torch.cuda.get_device_properties(device_index).multi_processor_count


def ptr(t: torch.Tensor | None) -> int:
  """Raw device pointer of ``t`` (0 for ``None``)."""

  return 0 if t is None else int(t.data_ptr())
