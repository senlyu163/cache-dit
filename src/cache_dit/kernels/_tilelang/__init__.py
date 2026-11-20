"""TileLang tcgen05 kernels for SVDQuant W4A4 (NVFP4 / INT4) on Blackwell, tuned for Jetson Thor.

Optional backend: ``tilelang`` is imported lazily, only when a kernel is built. See
``docs/developer_guide/SVDQ_TILELANG_THOR.md`` for the design, layouts and measured results.
"""

from __future__ import annotations

import functools
import importlib.util


@functools.lru_cache(maxsize=None)
def is_tilelang_available() -> bool:
  """Return whether TileLang is importable and the current GPU supports tcgen05 (SM100 family).

  :returns: ``True`` on CUDA devices with compute capability 10.x or 11.x (e.g. B200, Jetson Thor)
    when the ``tilelang`` package can be found.
  """

  if importlib.util.find_spec("tilelang") is None:
    return False
  try:
    import torch

    if not torch.cuda.is_available():
      return False
    major, _ = torch.cuda.get_device_capability()
  except Exception:  # pragma: no cover - defensive
    return False
  return major in (10, 11)


__all__ = ["is_tilelang_available"]
