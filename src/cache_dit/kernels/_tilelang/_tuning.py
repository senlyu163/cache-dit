"""Kernel-config selection of the TileLang SVDQ NVFP4 kernels, tuned on Jetson Thor (20 SMs, sm_110a).

``configs/thor_sm110.json`` (written by ``tools/tilelang/autotune_svdq_thor.py``) holds measured
winners per (kind, N, K, rank, M-bucket); shapes without an entry use the rules below, which are
derived from the same measurements (see ``docs/developer_guide/SVDQ_TILELANG_THOR.md``):

* GEMM: 2-CTA ``cta_group::2`` 256 x 256 pair tiles (each SM receives only half of the W tile; the
  mainloop is bound by L2 -> SM bytes), 4 stages, BF16 output stored with ``evict_first``;
* tile order: ``raster="n"`` (N fastest inside M panels) when A is the larger operand,
  ``raster="m"`` (M fastest inside N panels of 8 tiles) when W is; W is loaded ``evict_last`` and A
  with the default policy (the producer already left A in L2 with ``evict_last``; ``evict_first``
  on an operand lets dirty lines of the *previous* kernel outlive it);
* producer: one persistent CTA per SM over equal unit ranges, 256-column stages; the ``x`` stream
  is loaded ``evict_first`` and the codes / scales are stored ``evict_last``, so the GEMM that runs
  next reads its A operand from L2 (end to end 405 -> 348 us at 4096x3072x3072).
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
  """Heuristic GEMM config (see the module docstring), matching the tuned Thor entries."""

  del rank
  a_bytes = m * k // 2 * 9 // 8  # codes + scale atoms
  w_bytes = n * k // 2 * 9 // 8
  n_tiles = ceil_div(n, 256)
  pairs = ceil_div(ceil_div(m, 128), 2)
  cfg = {
    "block_N": 256,
    "num_stages": 4,
    "cta2": True,
    "out_policy": "evict_first",
    "a_policy": None,
    "w_policy": "evict_last",
  }
  if w_bytes > a_bytes:
    # W is the big operand: N panels of 8 tiles, M fastest inside a panel (the panel's W stays
    # in L2 while A is re-read per panel).
    cfg.update(raster="m", swizzle=min(8, n_tiles))
  else:
    # A is the big operand: M panels, N fastest (W re-read per panel); long K wants wider panels.
    cfg.update(raster="n", swizzle=min(2 if k <= 4096 else 8, pairs))
  return cfg


def default_quant_config(m: int, k: int, rank: int) -> dict:
  """Heuristic producer config."""

  del m, k, rank
  return {"num_stages": 4, "stage_k": 256, "x_policy": "evict_first", "q_policy": "evict_last"}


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
