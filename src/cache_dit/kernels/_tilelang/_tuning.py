"""Kernel-config selection of the TileLang SVDQ NVFP4 kernels, tuned on Jetson Thor (20 SMs, sm_110a).

``configs/thor_sm110.json`` (written by ``tools/tilelang/autotune_svdq_thor.py``) holds measured
winners per (kind, N, K, rank, M-bucket); shapes without an entry use the rules below, which are
derived from the same measurements (see ``docs/developer_guide/SVDQ_TILELANG_THOR.md``):

* GEMM: 2-CTA ``cta_group::2`` 256 x 256 pair tiles (each SM receives only half of the W tile; the
  mainloop is bound by L2 -> SM bytes), 4 stages, BF16 output stored with ``evict_first``;
* tile order: the operand that is re-streamed per panel must stay L2 resident (32 MB on Thor) while
  the other one streams through exactly once. ``raster="n"`` (N fastest) re-streams W per M panel,
  ``raster="m"`` re-streams A per N panel; the re-streamed operand is loaded ``evict_last`` and the
  streamed one with the default policy (``evict_first`` there lets dirty lines of the *previous*
  kernel outlive it);
* producer: one persistent CTA per SM over equal unit ranges, ``x`` loaded ``evict_first``.
"""

from __future__ import annotations

import functools
import json
import os
from pathlib import Path

from ._compile import num_sms
from ._layouts import ceil_div

_CONFIG_FILE = Path(__file__).with_name("configs") / "thor_sm110.json"
_M_BUCKETS = (128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768)
_L2_BYTES = 32 * 1024 * 1024


def m_bucket(m: int) -> int:
  """Smallest tuning bucket >= ``m`` (the largest bucket for anything bigger)."""

  for b in _M_BUCKETS:
    if m <= b:
      return b
  return _M_BUCKETS[-1]


@functools.lru_cache(maxsize=1)
def _load_overrides() -> dict:
  path = Path(os.environ.get("CACHE_DIT_TL_SVDQ_CONFIGS", str(_CONFIG_FILE)))
  if not path.is_file():
    return {}
  try:
    return json.loads(path.read_text()).get("configs", {})
  except Exception:  # pragma: no cover - a broken file must not break inference
    return {}


def config_key(kind: str, n: int, k: int, rank: int, m: int) -> str:
  return f"{kind}|N{n}|K{k}|R{rank}|M{m_bucket(m)}"


def default_gemm_config(m: int, n: int, k: int, rank: int) -> dict:
  """Heuristic GEMM config (see the module docstring)."""

  del rank
  a_bytes = m * k // 2 * 9 // 8  # codes + scale atoms
  w_bytes = n * k // 2 * 9 // 8
  cfg = {"block_N": 256, "num_stages": 4, "cta2": True, "out_policy": "evict_first"}
  n_tiles = ceil_div(n, 256)
  pairs = ceil_div(ceil_div(m, 128), 2)
  if w_bytes > a_bytes:
    # W is the big operand: stream it once (N panels) and re-read A from L2.
    if a_bytes <= _L2_BYTES // 2:
      cfg.update(raster="m", swizzle=min(4, n_tiles), a_policy="evict_last", w_policy=None)
    else:
      cfg.update(raster="m", swizzle=n_tiles, a_policy=None, w_policy="evict_last")
  else:
    # A is the big operand: stream it once (M panels) and re-read W from L2.
    if w_bytes <= _L2_BYTES // 2:
      cfg.update(raster="n", swizzle=min(2, pairs), a_policy=None, w_policy="evict_last")
    else:
      cfg.update(raster="m", swizzle=n_tiles, a_policy=None, w_policy="evict_last")
  return cfg


def default_quant_config(m: int, k: int, rank: int) -> dict:
  """Heuristic producer config."""

  del m, k, rank
  return {"num_stages": 4, "x_policy": "evict_first"}


def gemm_config(m: int, n: int, k: int, rank: int) -> dict:
  """GEMM config: tuned override for this (N, K, rank, M-bucket) if present, else the heuristic."""

  cfg = default_gemm_config(m, n, k, rank)
  cfg.update(_load_overrides().get(config_key("gemm", n, k, rank, m), {}))
  return cfg


def quant_config(m: int, k: int, rank: int) -> dict:
  """Producer config: tuned override if present, else the heuristic."""

  cfg = default_quant_config(m, k, rank)
  cfg.update(_load_overrides().get(config_key("quant", 0, k, rank, m), {}))
  return cfg


__all__ = [
  "config_key", "default_gemm_config", "default_quant_config", "gemm_config", "quant_config",
  "m_bucket", "num_sms"
]
