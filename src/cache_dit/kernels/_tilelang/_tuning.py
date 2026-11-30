"""Kernel-config selection of the TileLang SVDQ NVFP4 kernels: tuned tables plus heuristics.

Tuned entries map ``kind|N{n}|K{k}|R{rank}|M{m}`` (``kind`` is ``gemm``, or ``quant`` with
``N0``; ``M`` is the token count the entry was measured at) to kernel-builder kwargs. Sources,
highest priority first (for an identical key the higher source wins):

1. tables registered in-process with :func:`register_configs`;
2. files listed in ``CACHE_DIT_TL_SVDQ_CONFIGS`` (``os.pathsep``-separated);
3. the per-device table the autotuner writes by default, :func:`user_config_path`
   (directory ``$CACHE_DIT_TL_SVDQ_CACHE_DIR``, default ``~/.cache/cache_dit/tilelang_svdq``);
4. the table shipped with cache-dit, ``configs/thor_sm110.json`` (Jetson Thor).

A file is used only when its ``device`` record matches the current GPU (compute capability and SM
count). A query ``(kind, N, K, rank, M)`` uses the entry of the same ``(kind, N, K, rank)`` whose M
is nearest on a log scale, if that M is within a factor of 2; otherwise these heuristics apply
(derived from the Thor measurements, see ``docs/developer_guide/SVDQ_TILELANG_THOR.md``):

* GEMM: 2-CTA ``cta_group::2`` 256 x 256 pair tiles (each SM receives only half of the W tile; the
  mainloop is bound by L2 -> SM bytes), 4 stages, BF16 output stored with ``evict_first``;
* tile order: ``raster="n"`` (N fastest inside M panels) when A is the larger operand,
  ``raster="m"`` (M fastest inside N panels of 8 tiles) when W is; W is loaded ``evict_last`` and A
  with the default policy (the producer already left A in L2 with ``evict_last``; ``evict_first``
  on an operand lets dirty lines of the *previous* kernel outlive it);
* producer: one persistent CTA per SM over equal unit ranges, 256-column stages; the ``x`` stream
  is loaded ``evict_first`` and the codes / scales are stored ``evict_last``, so the GEMM that runs
  next reads its A operand from L2 (end to end 405 -> 348 us at 4096x3072x3072).

New shapes are tuned with :mod:`cache_dit.kernels._tilelang.autotune`, which also provides
:func:`record_shapes` to collect the shapes a model launches.
"""

from __future__ import annotations

import contextlib
import functools
import json
import math
import os
import re
import threading
from pathlib import Path
from typing import Iterator, NamedTuple

from ._compile import num_sms
from ._layouts import ceil_div

SHIPPED_CONFIG_FILE = Path(__file__).with_name("configs") / "thor_sm110.json"
ENV_CONFIG_FILES = "CACHE_DIT_TL_SVDQ_CONFIGS"
ENV_CACHE_DIR = "CACHE_DIT_TL_SVDQ_CACHE_DIR"
FORMAT_VERSION = 2
_MAX_M_RATIO = 2.0  # tuned entries apply to M within this factor of the tuned M
_KEY_RE = re.compile(r"^(gemm|quant)\|N(\d+)\|K(\d+)\|R(\d+)\|M(\d+)$")
_LOCK = threading.Lock()
_REGISTERED: list[dict] = []  # in-process tables, later entries win


# ----------------------------------------------------------------------------------------------
# Shapes and shape recording
# ----------------------------------------------------------------------------------------------
class SVDQShape(NamedTuple):
  """One SVDQ linear launch: ``x [m, k] -> y [m, n]`` with LoRA rank ``rank``."""

  m: int
  n: int
  k: int
  rank: int
  has_scale: bool = True
  has_bias: bool = True

  def __str__(self) -> str:
    return f"{self.m}x{self.n}x{self.k}:r{self.rank}"


class ShapeRecorder:
  """Shapes and launch counts of the TileLang SVDQ GEMMs launched inside :func:`record_shapes`."""

  def __init__(self) -> None:
    self.counts: dict[SVDQShape, int] = {}

  def add(self, shape: SVDQShape) -> None:
    self.counts[shape] = self.counts.get(shape, 0) + 1

  @property
  def shapes(self) -> list[SVDQShape]:
    return sorted(self.counts)

  def __len__(self) -> int:
    return len(self.counts)

  def __iter__(self) -> Iterator[SVDQShape]:
    return iter(self.shapes)

  def save(self, path: str | os.PathLike) -> None:
    """Write the shapes and counts as JSON (input of ``autotune --shapes-file``)."""

    rows = [dict(s._asdict(), count=c) for s, c in sorted(self.counts.items())]
    Path(path).write_text(json.dumps(rows, indent=1) + "\n")


_RECORDERS: list[ShapeRecorder] = []


@contextlib.contextmanager
def record_shapes() -> Iterator[ShapeRecorder]:
  """Record every TileLang SVDQ GEMM launch (shape and count) inside the ``with`` block.

  Launches replayed from a CUDA graph do not run Python and are not recorded; record during an
  eager (or graph-capturing) run.
  """

  rec = ShapeRecorder()
  _RECORDERS.append(rec)
  try:
    yield rec
  finally:
    _RECORDERS.remove(rec)


def note_gemm_launch(m: int, n: int, k: int, rank: int, has_scale: bool, has_bias: bool) -> None:
  """Called by the GEMM launcher; records the shape when a :func:`record_shapes` block is active."""

  if _RECORDERS:
    shape = SVDQShape(int(m), int(n), int(k), int(rank), bool(has_scale), bool(has_bias))
    for rec in _RECORDERS:
      rec.add(shape)


# ----------------------------------------------------------------------------------------------
# Device signature and config files
# ----------------------------------------------------------------------------------------------
def device_signature(device=None) -> dict | None:
  """``{"name", "capability", "sms"}`` of the current (or given) CUDA device, ``None`` without CUDA."""

  try:
    import torch

    if not torch.cuda.is_available():
      return None
    index = torch.cuda.current_device() if device is None else torch.device(device).index
    props = torch.cuda.get_device_properties(0 if index is None else index)
  except Exception:  # pragma: no cover - defensive
    return None
  return {
    "name": props.name,
    "capability": [props.major, props.minor],
    "sms": props.multi_processor_count
  }


def _file_device(data: dict) -> dict | None:
  dev = data.get("device")
  if isinstance(dev, str):  # version-1 tables: {"device": name, "sms": n}
    return {"name": dev, "sms": data.get("sms")}
  return dev if isinstance(dev, dict) else None


def device_matches(record: dict | None, signature: dict | None = None) -> bool:
  """Whether a table's ``device`` record fits the current GPU (unknown fields are not checked)."""

  sig = device_signature() if signature is None else signature
  if record is None or sig is None:
    return True
  cap, sms = record.get("capability"), record.get("sms")
  if cap is not None and list(cap) != list(sig["capability"]):
    return False
  return sms is None or int(sms) == int(sig["sms"])


def user_config_path(device=None) -> Path:
  """Per-device table written by the autotuner (and loaded automatically at runtime)."""

  base = os.environ.get(ENV_CACHE_DIR)
  if not base:
    cache = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    base = str(Path(cache) / "cache_dit" / "tilelang_svdq")
  sig = device_signature(device)
  if sig is None:
    name = "no_cuda"
  else:
    slug = re.sub(r"[^A-Za-z0-9]+", "_", sig["name"]).strip("_")
    name = f"{slug}_sm{sig['capability'][0]}{sig['capability'][1]}_{sig['sms']}sm"
  return Path(base) / f"{name}.json"


def read_config_file(path: str | os.PathLike, *, check_device: bool = True) -> dict:
  """Tuned entries ``{key: config}`` of a table; ``{}`` when missing, unreadable or for another GPU."""

  p = Path(path)
  if not p.is_file():
    return {}
  try:
    data = json.loads(p.read_text())
  except Exception:  # a broken file must not break inference
    import warnings

    warnings.warn(f"ignoring unreadable TileLang SVDQ config table {p}")
    return {}
  if check_device and not device_matches(_file_device(data)):
    return {}
  configs = data.get("configs", {})
  return {k: dict(v) for k, v in configs.items() if _KEY_RE.match(k) and isinstance(v, dict)}


def config_key(kind: str, n: int, k: int, rank: int, m: int) -> str:
  """Table key of a tuned entry (``n`` is 0 for the producer)."""

  return f"{kind}|N{int(n)}|K{int(k)}|R{int(rank)}|M{int(m)}"


def _sources() -> list[dict]:
  """All tables, lowest priority first."""

  tables = [read_config_file(SHIPPED_CONFIG_FILE), read_config_file(user_config_path())]
  for path in reversed([p for p in os.environ.get(ENV_CONFIG_FILES, "").split(os.pathsep) if p]):
    tables.append(read_config_file(path))
  return tables + list(_REGISTERED)


@functools.lru_cache(maxsize=1)
def _index() -> dict:
  merged: dict[str, dict] = {}
  for table in _sources():
    merged.update(table)
  index: dict[tuple, list] = {}
  for key, cfg in merged.items():
    kind, n, k, rank, m = _KEY_RE.match(key).groups()
    index.setdefault((kind, int(n), int(k), int(rank)), []).append((int(m), cfg))
  return index


def tuned_entries() -> dict[str, dict]:
  """The merged view of all active tables, ``{key: config}``."""

  return {
    config_key(kind, n, k, rank, m): dict(cfg)
    for (kind, n, k, rank), rows in _index().items()
    for m, cfg in rows
  }


def _lookup(kind: str, n: int, k: int, rank: int, m: int) -> tuple[int, dict] | None:
  rows = _index().get((kind, int(n), int(k), int(rank)))
  if not rows or m <= 0:
    return None
  lm = math.log2(m)
  tm, cfg = min(rows, key=lambda r: (abs(math.log2(r[0]) - lm), -r[0]))
  if abs(math.log2(tm) - lm) > math.log2(_MAX_M_RATIO) + 1e-9:
    return None
  return tm, cfg


def reload_configs() -> None:
  """Re-read every table (after a file was written or ``CACHE_DIT_TL_SVDQ_CONFIGS`` changed)."""

  _index.cache_clear()
  _resolved.cache_clear()


def register_configs(source: dict | str | os.PathLike, *, check_device: bool = True) -> int:
  """Activate a tuned table in this process with the highest priority.

  :param source: A table file path, a parsed table (``{"configs": {...}, "device": ...}``) or a
    plain ``{key: config}`` mapping.
  :param check_device: Ignore tables tuned on another GPU (compute capability / SM count).
  :returns: Number of entries activated.
  """

  if isinstance(source, (str, os.PathLike)):
    entries = read_config_file(source, check_device=check_device)
  elif "configs" in source:
    ok = not check_device or device_matches(_file_device(source))
    entries = {k: dict(v) for k, v in source["configs"].items() if _KEY_RE.match(k)} if ok else {}
  else:
    bad = [k for k in source if not _KEY_RE.match(k)]
    if bad:
      raise ValueError(f"invalid TileLang SVDQ config keys: {bad[:3]}")
    entries = {k: dict(v) for k, v in source.items()}
  with _LOCK:
    _REGISTERED.append(entries)
    reload_configs()
  return len(entries)


def clear_registered_configs() -> None:
  """Drop the tables added with :func:`register_configs`."""

  with _LOCK:
    _REGISTERED.clear()
    reload_configs()


# ----------------------------------------------------------------------------------------------
# Heuristics and lookup
# ----------------------------------------------------------------------------------------------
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


@functools.lru_cache(maxsize=4096)
def _resolved(kind: str, m: int, n: int, k: int, rank: int) -> tuple:
  if kind == "gemm":
    cfg = default_gemm_config(m, n, k, rank)
  else:
    cfg = default_quant_config(m, k, rank)
  hit = _lookup(kind, n, k, rank, m)
  if hit is not None:
    cfg.update(hit[1])
  return tuple(sorted(cfg.items()))


def gemm_config(m: int, n: int, k: int, rank: int) -> dict:
  """GEMM config: the nearest tuned entry for (N, K, rank) within 2x of M, else the heuristic."""

  return dict(_resolved("gemm", int(m), int(n), int(k), int(rank)))


def quant_config(m: int, k: int, rank: int) -> dict:
  """Producer config: the nearest tuned entry for (K, rank) within 2x of M, else the heuristic."""

  return dict(_resolved("quant", int(m), 0, int(k), int(rank)))


def config_source(kind: str, m: int, n: int, k: int, rank: int) -> str:
  """Human-readable origin of the config :func:`gemm_config` / :func:`quant_config` would use."""

  hit = _lookup(kind, 0 if kind == "quant" else n, k, rank, m)
  return "heuristic" if hit is None else f"tuned at M={hit[0]}"


__all__ = [
  "SVDQShape", "ShapeRecorder", "record_shapes", "note_gemm_launch", "device_signature",
  "device_matches", "user_config_path", "read_config_file", "config_key", "tuned_entries",
  "reload_configs", "register_configs", "clear_registered_configs", "default_gemm_config",
  "default_quant_config", "gemm_config", "quant_config", "config_source", "num_sms",
  "SHIPPED_CONFIG_FILE", "ENV_CONFIG_FILES", "ENV_CACHE_DIR", "FORMAT_VERSION"
]
