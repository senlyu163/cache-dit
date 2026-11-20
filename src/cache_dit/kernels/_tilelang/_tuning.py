"""Kernel-config selection of the TileLang SVDQ kernels, tuned on Jetson Thor (20 SMs, sm_110a).

Defaults are rules derived from measurements on Thor (see
``docs/developer_guide/SVDQ_TILELANG_THOR.md``); ``configs/thor_sm110.json`` (written by
``tools/tilelang/autotune_svdq_thor.py``) overrides them per (format, N, K, rank, M-bucket).

NVFP4 GEMM findings on Thor (4096x3072x3072, rank 32):

* BN = 256 (one 128 x 256 TMEM accumulator, two epilogue warpgroups) beats BN = 128: the weight tile
  is shared by twice the FLOPs, which matters because L2 -> SM bandwidth, not the tensor core, limits
  the mainloop;
* 2-CTA clusters with the weight tile TMA-multicast (``cluster_m``) cut the L2 traffic again;
* storing the BF16 output straight from registers frees 32 KB of shared memory for a 4th stage;
* row-major tile order (N fastest) with swizzle group 2 keeps concurrently written output rows
  contiguous in DRAM pages: 214 -> 186 us, on par with cuBLASLt's NVFP4 GEMM (which does not fuse
  the LoRA / scale / bias work).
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


def _key(kind: str, fp4: bool, n: int, k: int, rank: int, m: int) -> str:
  return f"{kind}|{'fp4' if fp4 else 'int4'}|N{n}|K{k}|R{rank}|M{m_bucket(m)}"


def default_gemm_config(m: int, n: int, k: int, rank: int, fp4: bool) -> dict:
  """Heuristic GEMM config (see the module docstring)."""

  sms = num_sms()
  if fp4:
    tiles_256 = ceil_div(m, 128) * ceil_div(n, 256)
    block_n = 256 if tiles_256 >= sms else 128
    cfg = {
      "block_N": block_n,
      "num_stages": 4 if block_n == 256 else 6,
      "group_size": 2,
      "column_major": False,
      "cluster_m": ceil_div(m, 128) >= 2 and sms % 2 == 0,
      "w_evict_last": True,
      "direct_store": True,
    }
    return cfg
  # INT4 (dequantize-to-16-bit tcgen05 GEMM)
  return {
    "block_N": 128,
    "num_stages": 4,
    "group_size": 2,
    "column_major": False,
  }


def default_quant_config(m: int, k: int, rank: int, fp4: bool) -> dict:
  """Heuristic producer config."""

  return {"num_stages": 4, "sub_tiles": 2, "x_evict_first": True, "staged_store": True}


def gemm_config(m: int, n: int, k: int, rank: int, fp4: bool) -> dict:
  """GEMM config: tuned override for this (N, K, rank, M-bucket) if present, else the heuristic."""

  cfg = default_gemm_config(m, n, k, rank, fp4)
  cfg.update(_load_overrides().get(_key("gemm", fp4, n, k, rank, m), {}))
  return cfg


def quant_config(m: int, k: int, rank: int, fp4: bool) -> dict:
  """Producer config: tuned override if present, else the heuristic."""

  cfg = default_quant_config(m, k, rank, fp4)
  cfg.update(_load_overrides().get(_key("quant", fp4, 0, k, rank, m), {}))
  return cfg
