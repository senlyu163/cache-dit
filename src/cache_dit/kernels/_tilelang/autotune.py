"""Autotune the TileLang SVDQ W4A4 NVFP4 kernels for the shapes of any model or project.

The producer and the GEMM are compiled for fixed ``(M, N, K, rank)`` and their best launch config
(tile order, panel width, cluster / 2-CTA mode, pipeline depth, L2 policies, ...) depends on the
shape. This module measures candidate configs for given shapes on the current GPU and stores the
winners in a tuned table that the kernels consult at launch (see :mod:`._tuning`).

Workflow
--------
1. Collect the shapes: ``M`` = tokens per call, ``N`` = out features, ``K`` = in features, the LoRA
   rank. Either list them, or record one real run (every TileLang SVDQ GEMM launched inside the
   block is recorded with its launch count, used as the weight of the shape)::

     from cache_dit.kernels._tilelang.autotune import record_shapes, tune
     with record_shapes() as rec:
       pipe(prompt, height=1024, width=1024)    # any eager run of the quantized model
     rec.save("svdq_shapes.json")                # optional, for the CLI

2. Tune (each shape compiles ~20-40 kernels in parallel worker processes, then times them)::

     tune(rec)                                                  # Python
     cache-dit-svdq-autotune --shapes-file svdq_shapes.json     # CLI, same options
     cache-dit-svdq-autotune --shape 4096x5120x5120 --shape 4096x13824x5120 --rank 32

   The winners are merged into the per-device user table (``_tuning.user_config_path()``,
   ``~/.cache/cache_dit/tilelang_svdq/<gpu>.json``) or into ``out=`` / ``--out``.

3. Use: nothing to do in this process (the table is reloaded) or for the default user table. A
   table kept with another project is activated with ``CACHE_DIT_TL_SVDQ_CONFIGS=/path/t.json``
   or ``_tuning.register_configs("/path/t.json")``. A tuned entry also serves M within a factor of 2
   of the tuned M; tune every token count you run for the best result.

Measurement: the objective is the time of the producer + GEMM pair as a model runs them. Enough
independent layers (own activations, weights, outputs) are cycled through that the rotation holds
3x the L2 cache in total and in weights, each config is timed in a CUDA graph, all candidates of a
shape are replayed round-robin (median of ``trials``) and the L2 is flushed with clean lines
before every timed replay. The GEMM is tuned first (default producer), then the
producer (best GEMMs, weighted over every GEMM shape sharing the producer shape), then the best
GEMMs are re-timed with the chosen producer. Every candidate's outputs are compared with the
default config's, which is itself checked against a PyTorch reference.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import os
import statistics
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import torch

from . import _layouts as L
from ._compile import num_sms, ptr
from ._tuning import (FORMAT_VERSION, SVDQShape, ShapeRecorder, config_key, config_source,
                      default_gemm_config, default_quant_config, device_signature, device_matches,
                      gemm_config, quant_config, read_config_file, record_shapes, register_configs,
                      reload_configs, tuned_entries, user_config_path)

_MAX_RANK = 256


# ----------------------------------------------------------------------------------------------
# Shapes
# ----------------------------------------------------------------------------------------------
def parse_shape(text: str, rank: int | None = None) -> SVDQShape:
  """``"MxNxK"`` or ``"MxNxK:rank"`` -> :class:`SVDQShape` (``rank`` is the default rank)."""

  body, _, r = text.strip().lower().partition(":")
  try:
    m, n, k = (int(v) for v in body.split("x"))
    rr = int(r.lstrip("r")) if r else rank
  except ValueError:
    raise ValueError(f"bad shape {text!r}; expected MxNxK or MxNxK:rank") from None
  if rr is None:
    raise ValueError(f"shape {text!r} has no rank (use MxNxK:rank or --rank)")
  return SVDQShape(m, n, k, rr)


def load_shapes(path: str | os.PathLike) -> dict[SVDQShape, int]:
  """Shapes and weights from a :meth:`ShapeRecorder.save` file (or a list of ``"MxNxK:r"``)."""

  rows = json.loads(Path(path).read_text())
  out: dict[SVDQShape, int] = {}
  for row in rows:
    if isinstance(row, str):
      shape, count = parse_shape(row), 1
    else:
      shape = SVDQShape(int(row["m"]), int(row["n"]), int(row["k"]), int(row["rank"]),
                        bool(row.get("has_scale", True)), bool(row.get("has_bias", True)))
      count = int(row.get("count", 1))
    out[shape] = out.get(shape, 0) + count
  return out


def _normalize(shapes) -> dict[SVDQShape, int]:
  if isinstance(shapes, ShapeRecorder):
    return dict(shapes.counts)
  if isinstance(shapes, dict):
    return {_as_shape(s): int(c) for s, c in shapes.items()}
  out: dict[SVDQShape, int] = {}
  for s in shapes:
    shape = _as_shape(s)
    out[shape] = out.get(shape, 0) + 1
  return out


def _as_shape(s) -> SVDQShape:
  if isinstance(s, SVDQShape):
    return s
  if isinstance(s, str):
    return parse_shape(s)
  return SVDQShape(*s)


def check_shape(s: SVDQShape) -> None:
  """Raise ``ValueError`` if the TileLang kernels do not support the shape."""

  problems = []
  if s.m < 1:
    problems.append("M >= 1")
  if s.n % 128:
    problems.append("N % 128 == 0")
  if s.k % 64:
    problems.append("K % 64 == 0")
  if s.rank % 16 or not 0 <= s.rank <= _MAX_RANK:
    problems.append(f"rank % 16 == 0 and rank <= {_MAX_RANK}")
  if problems:
    raise ValueError(f"unsupported SVDQ shape {s}: needs " + ", ".join(problems))


# ----------------------------------------------------------------------------------------------
# Candidate configs
# ----------------------------------------------------------------------------------------------
def _key(cfg: dict) -> str:
  return json.dumps(cfg, sort_keys=True)


def _dedupe(cfgs: Iterable[dict]) -> list[dict]:
  seen, out = set(), []
  for c in cfgs:
    k = _key(c)
    if k not in seen:
      seen.add(k)
      out.append(c)
  return out


def _widths(limit: int, extra: Iterable[int] = ()) -> list[int]:
  return sorted({max(1, min(w, limit)) for w in (1, 2, 4, 8, *extra)})


def gemm_candidates(s: SVDQShape, quick: bool = False) -> list[dict]:
  """Candidate GEMM configs for one shape; the heuristic config comes first."""

  m_blocks, n128, n256 = L.ceil_div(s.m, 128), L.ceil_div(s.n, 128), L.ceil_div(s.n, 256)
  pairs = L.ceil_div(m_blocks, 2)
  default = default_gemm_config(s.m, s.n, s.k, s.rank)
  pair = {"block_N": 256, "num_stages": 4, "cta2": True, "out_policy": "evict_first"}
  one = {"block_N": 128, "num_stages": 6, "cta2": False, "cluster": 1, "out_policy": "evict_first"}
  mc = {"block_N": 256, "num_stages": 4, "cta2": False, "cluster": 2, "out_policy": "evict_first"}
  pol_n = [(None, "evict_last"), (None, None)]
  pol_m = [(None, "evict_last"), ("evict_last", None), (None, None)]
  out = [default]
  if quick:
    if default["raster"] == "n":
      widths, pols = _widths(pairs), pol_n[:1]
    else:
      widths, pols = _widths(n256, (n256, )), pol_m[:2]
    for w in widths:
      for a_pol, w_pol in pols:
        out.append(dict(pair, raster=default["raster"], swizzle=w, a_policy=a_pol, w_policy=w_pol))
    out.append(dict(one, raster="n", swizzle=min(2, m_blocks), a_policy=None,
                    w_policy="evict_last"))
    out.append(dict(mc, raster="n", swizzle=min(2, m_blocks), a_policy=None, w_policy="evict_last"))
    return _dedupe(out)
  for w in _widths(pairs):
    for a_pol, w_pol in pol_n:
      out.append(dict(pair, raster="n", swizzle=w, a_policy=a_pol, w_policy=w_pol))
  for w in _widths(n256, (n256, )):
    for a_pol, w_pol in pol_m:
      out.append(dict(pair, raster="m", swizzle=w, a_policy=a_pol, w_policy=w_pol))
  out.append(dict(default, num_stages=5))
  for w in _widths(m_blocks)[:3]:
    out.append(dict(one, raster="n", swizzle=w, a_policy=None, w_policy="evict_last"))
  for w in _widths(n128)[:3]:
    out.append(dict(one, raster="m", swizzle=w, a_policy=None, w_policy="evict_last"))
  out.append(
    dict(one, cluster=2, raster="n", swizzle=min(2, m_blocks), a_policy=None,
         w_policy="evict_last"))
  out.append(dict(mc, raster="n", swizzle=min(2, m_blocks), a_policy=None, w_policy="evict_last"))
  return _dedupe(out)


def quant_candidates(m: int, k: int, rank: int, quick: bool = False) -> list[dict]:
  """Candidate producer configs for one ``(M, K, rank)``; the heuristic config comes first."""

  from .svdq_quant import stage_k_for, unit_partition

  units, _, _ = unit_partition(m, k, num_sms())
  default = default_quant_config(m, k, rank)
  pols = [("evict_first", "evict_last"), (None, "evict_last"), ("evict_first", None), (None, None)]
  stages = [(256, 4), (128, 3), (128, 4)]
  if quick:
    pols, stages = pols[:2], stages[:2]
  out = [default]
  for sk, st in stages:
    for x_pol, q_pol in pols:
      out.append({"num_stages": st, "stage_k": sk, "x_policy": x_pol, "q_policy": q_pol})
  if units < 8 * num_sms():  # few units per CTA: fewer, longer ranges can win
    ws = [16, 12, 10]
    if units < 2 * num_sms():
      # Small M (a few row blocks): the cross-CTA LoRA-down reduction (partials through global
      # memory + a counter) can cost more than it saves, down to one CTA per row block.
      m_blocks = -(-m // 128)
      ws += [m_blocks, 2 * m_blocks, 4 * m_blocks, 8, 6, 4, 3, 2]
    for w in dict.fromkeys(ws):
      if 0 < w < num_sms():
        out.append(dict(default, workers=w))
  # stage_k is capped by shared memory for large ranks: drop configs that build the same kernel
  seen, uniq = set(), []
  for c in out:
    eff = dict(c, stage_k=stage_k_for(rank, c.get("stage_k", 256)))
    k_ = _key(eff)
    if k_ not in seen:
      seen.add(k_)
      uniq.append(c)
  return uniq


# ----------------------------------------------------------------------------------------------
# Kernel builders / parallel pre-compilation
# ----------------------------------------------------------------------------------------------
def _quant_args(m: int, k: int, rank: int) -> tuple:
  return (m, k, rank, max(L.rank_pad(rank), 64), True)


def _gemm_args(s: SVDQShape) -> tuple:
  return (s.m, s.n, s.k, L.rank_pad(s.rank), s.rank, s.has_scale, s.has_bias)


def _build(task: tuple):
  kind, args, cfg = task
  if kind == "quant":
    from .svdq_quant import quantize_w4a4

    return quantize_w4a4(*args, **cfg)
  from .svdq_nvfp4 import gemm_w4a4_fp4

  return gemm_w4a4_fp4(*args, **cfg)


def _compile_worker(task: tuple) -> str | None:
  """Compile one kernel into TileLang's disk cache (runs in a spawned worker process)."""

  try:
    _build(task)
    return None
  except Exception as err:  # reported by the parent; the config is skipped there
    return f"{type(err).__name__}: {err}"


def default_jobs() -> int:
  return max(1, min(8, (os.cpu_count() or 2) // 2))


def precompile(tasks: list[tuple], jobs: int, log=print) -> None:
  """Compile kernels in ``jobs`` worker processes so the timing loop finds them in the disk cache."""

  from tilelang.env import env as tl_env

  uniq = list({repr(t): t for t in tasks}.values())
  if jobs <= 1 or not uniq or not tl_env.is_cache_enabled():
    return
  t0 = time.time()
  log(f"compiling {len(uniq)} kernels with {jobs} worker processes ...")
  try:
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=jobs, mp_context=ctx) as ex:
      futures = [ex.submit(_compile_worker, t) for t in uniq]
      for done, fut in enumerate(as_completed(futures), 1):
        fut.result()
        if done % 10 == 0 or done == len(uniq):
          log(f"  {done}/{len(uniq)} compiled ({time.time() - t0:.0f} s)")
  except Exception as err:  # e.g. a crashed worker: the parent compiles the rest serially
    log(f"parallel compilation failed ({err}); compiling in-process")


# ----------------------------------------------------------------------------------------------
# Measurement harness
# ----------------------------------------------------------------------------------------------
def _l2_bytes() -> int:
  try:
    return int(torch.cuda.get_device_properties(torch.cuda.current_device()).L2_cache_size)
  except Exception:  # pragma: no cover
    return 32 << 20


def _layers_for(per_layer: int, reused: int, layers: int | None) -> int:
  """Layers to cycle through: the rotation must hold 3x the L2 cache in total *and* in the
  smallest re-read operand (a GEMM's weights), so nothing a layer touched is still in L2 when the
  same layer runs again -- as in a model, where many other layers run in between."""

  if layers:
    return max(1, int(layers))
  l2 = _l2_bytes()
  want = max(math.ceil(3 * l2 / max(per_layer, 1)), math.ceil(3 * l2 / max(reused, 1)))
  free, _ = torch.cuda.mem_get_info()
  fit = max(2, int(0.4 * free) // max(per_layer, 1))
  return int(max(2, min(64, want, fit)))


class _Producer:
  """Rotating-layer producer operands of one ``(M, K, rank)``."""

  def __init__(self, m: int, k: int, rank: int, layers: int, gen: torch.Generator):
    from .svdq import _rcp_smooth, alloc_quant_outputs

    self.m, self.k, self.rank, self.layers = m, k, rank, layers
    dev = "cuda"
    self.x = [(torch.randn(m, k, generator=gen) * 2).to(torch.bfloat16).to(dev)
              for _ in range(layers)]
    self.rs = _rcp_smooth((torch.rand(k, generator=gen) + 0.5).to(torch.bfloat16).to(dev))
    self.pdt = ((torch.randn(rank, k, generator=gen) *
                 0.05).to(torch.bfloat16).to(dev) if rank else None)
    self.outs = [alloc_quant_outputs(m, k, L.rank_pad(rank), dev) for _ in range(layers)]
    for qa, asc, la in self.outs:
      qa.untyped_storage().fill_(0)
      asc.zero_()
      la.zero_()

  @staticmethod
  def bytes_per_layer(m: int, k: int, rank: int) -> int:
    return m * k * 2 + L.ceil_div(m, 128) * 128 * k // 2 + m * k // 16 + m * max(
      L.rank_pad(rank), 64) * 2


def _gemm_weight_bytes(s: SVDQShape) -> int:
  return s.n * s.k // 2 + s.n * s.k // 16 + s.n * L.rank_pad(s.rank) * 2


class _Gemm:
  """Rotating-layer GEMM operands of one shape."""

  def __init__(self, s: SVDQShape, layers: int, gen: torch.Generator):
    dev, rp = "cuda", L.rank_pad(s.rank)
    tile = L.tile_codes if L.codes_tiled(s.k) else (lambda c: c)
    self.s, self.layers = s, layers
    self.w = [
      tile(torch.randint(0, 256, (s.n, s.k // 2), generator=gen, dtype=torch.uint8)).to(dev)
      for _ in range(layers)
    ]
    self.wsf = [
      L.pack_sf_atoms(
        (torch.rand(s.n, s.k // 16, generator=gen) * 2 + 0.25).to(torch.float8_e4m3fn)).to(dev)
      for _ in range(layers)
    ]
    self.lu = [(torch.randn(s.n, rp, generator=gen) * 0.1).to(torch.bfloat16).to(dev)
               for _ in range(layers)] if s.rank else [None] * layers
    self.sc = (torch.rand(s.n, generator=gen) + 0.5).to(dev) if s.has_scale else None
    self.bias = torch.randn(s.n, generator=gen).to(torch.bfloat16).to(dev) if s.has_bias else None
    self.out = [torch.zeros(s.m, s.n, dtype=torch.bfloat16, device=dev) for _ in range(layers)]

  @staticmethod
  def bytes_per_layer(s: SVDQShape) -> int:
    return _gemm_weight_bytes(s) + s.m * s.n * 2


def _pair_runner(p: _Producer, g: _Gemm, qk, gk, qcfg: dict):
  from .svdq_quant import quant_scratch

  part, cnt = quant_scratch(p.m, p.k, p.rank, qcfg.get("workers"), "cuda") if p.rank else (None,
                                                                                           None)
  qargs = [(ptr(p.x[i]), ptr(p.rs), ptr(p.pdt), ptr(p.outs[i][0]), ptr(p.outs[i][1]),
            ptr(p.outs[i][2]), ptr(part), ptr(cnt)) for i in range(p.layers)]
  gargs = [(ptr(p.outs[i][0]), ptr(p.outs[i][1]), ptr(g.w[i]), ptr(g.wsf[i]),
            ptr(p.outs[i][2]) if p.rank else 0, ptr(g.lu[i]), ptr(g.sc), ptr(g.bias), ptr(g.out[i]))
           for i in range(p.layers)]
  state = [0]

  def run():
    i = state[0] % p.layers
    state[0] += 1
    qk(*qargs[i])
    gk(*gargs[i])

  def run_layer0():
    qk(*qargs[0])
    gk(*gargs[0])

  return run, run_layer0


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
  a, b = a.float(), b.float()
  return float((a - b).norm() / b.norm().clamp_min(1e-12))


def _reference_check(p: _Producer, g: _Gemm, rows: int = 128) -> float:
  """Rel. L2 error of the default pair's first ``rows`` output rows vs a PyTorch reference."""

  from . import _reference as ref

  s, m, k = g.s, p.m, p.k
  r = min(rows, m)
  qa, asc, la = p.outs[0]
  if L.codes_tiled(k):
    a_rm = L.untile_codes(qa.as_strided((L.ceil_div(m, 128) * 128, k // 2), (k // 2, 1)), m)
    w_rm = L.untile_codes(g.w[0], s.n)
  else:
    a_rm, w_rm = qa, g.w[0]
  a_deq = ref.dequant_nvfp4(L.unpack_nibbles(a_rm[:r]), L.unpack_sf_atoms(asc, m, k // 16)[:r])
  w_deq = ref.dequant_nvfp4(L.unpack_nibbles(w_rm), L.unpack_sf_atoms(g.wsf[0], s.n, k // 16))
  acc = a_deq @ w_deq.T
  if s.rank:
    acc += la[:r, :s.rank].float() @ g.lu[0][:, :s.rank].float().T
  if g.sc is not None:
    acc = acc * g.sc.float()[None, :]
  if g.bias is not None:
    acc = acc + g.bias.float()[None, :]
  return _rel_l2(g.out[0][:r], acc.to(torch.bfloat16))


def _graph(fn, calls: int) -> torch.cuda.CUDAGraph:
  stream = torch.cuda.Stream()
  stream.wait_stream(torch.cuda.current_stream())
  with torch.cuda.stream(stream):
    fn()
    fn()
  torch.cuda.current_stream().wait_stream(stream)
  torch.cuda.synchronize()
  graph = torch.cuda.CUDAGraph()
  with torch.cuda.graph(graph, stream=stream):
    for _ in range(calls):
      fn()
  torch.cuda.synchronize()
  return graph


_FLUSH: list[torch.Tensor] = []


def _flush_l2() -> None:
  """Replace the L2 contents with clean lines (a read-only pass over 2x the L2 size), so a
  candidate's timing does not depend on what the previously timed candidate left in L2."""

  if not _FLUSH:
    _FLUSH.append(torch.ones(2 * _l2_bytes() // 4, dtype=torch.float32, device="cuda"))
  _FLUSH[0].sum()


def _median_us(fns: list, calls: int, trials: int) -> list[float]:
  graphs = [_graph(fn, calls) for fn in fns]
  for g in graphs:
    g.replay()
  torch.cuda.synchronize()
  samples = [[] for _ in graphs]
  start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
  for _ in range(trials):
    for i, g in enumerate(graphs):
      _flush_l2()
      start.record()
      g.replay()
      end.record()
      end.synchronize()
      samples[i].append(start.elapsed_time(end) * 1000.0 / calls)
  del graphs
  return [statistics.median(v) for v in samples]


# ----------------------------------------------------------------------------------------------
# Tuning
# ----------------------------------------------------------------------------------------------
@dataclass
class ShapeResult:
  shape: SVDQShape
  weight: int
  default_us: float
  tuned_us: float
  gemm: dict
  quant: dict
  gemm_tested: int
  quant_tested: int
  rejected: list[str] = field(default_factory=list)

  @property
  def speedup(self) -> float:
    return self.default_us / self.tuned_us if self.tuned_us > 0 else float("nan")


@dataclass
class TuneReport:
  results: list[ShapeResult]
  out: Path | None
  seconds: float

  def table(self) -> str:
    lines = [
      "| shape (MxNxK:rank) | weight | default us | tuned us | speedup | GEMM | producer |",
      "|---|---:|---:|---:|---:|---|---|"
    ]
    for r in self.results:
      g = r.gemm
      gdesc = (f"BN{g['block_N']} {'2cta' if g.get('cta2') else 'c' + str(g.get('cluster', 1))} "
               f"s{g['num_stages']} {g['raster']}{g['swizzle']} a:{g.get('a_policy')} "
               f"w:{g.get('w_policy')}")
      q = r.quant
      qdesc = (f"k{q.get('stage_k', 256)} s{q['num_stages']} x:{q.get('x_policy')} "
               f"q:{q.get('q_policy')}" + (f" w{q['workers']}" if q.get("workers") else ""))
      lines.append(f"| {r.shape} | {r.weight} | {r.default_us:.1f} | {r.tuned_us:.1f} | "
                   f"{r.speedup:.3f} | {gdesc} | {qdesc} |")
    return "\n".join(lines)


def _try_build(task, rejected: list[str], label: str):
  try:
    return _build(task)
  except Exception as err:
    rejected.append(f"{label} {task[2]}: build failed: {type(err).__name__}: {err}")
    return None


def tune(shapes,
         *,
         out: str | os.PathLike | None = None,
         quick: bool = False,
         jobs: int | None = None,
         trials: int = 5,
         layers: int | None = None,
         limit: int | None = None,
         write: bool = True,
         log=print) -> TuneReport:
  """Tune the producer and GEMM configs of ``shapes`` on the current GPU and store the winners.

  :param shapes: A :class:`ShapeRecorder` (launch counts are the weights), a ``{shape: weight}``
    dict, or an iterable of :class:`SVDQShape` / ``(m, n, k, rank)`` tuples / ``"MxNxK:rank"``.
  :param out: Table to merge the winners into (default: :func:`_tuning.user_config_path`). It is
    activated in this process right away.
  :param quick: Smaller candidate sets (about a third of the compile and timing work).
  :param jobs: Worker processes compiling the candidates (default: half the CPU cores, <= 8).
  :param trials: Timed replays per candidate (median).
  :param layers: Independent layers cycled through (default: enough for 3x the L2 size).
  :param limit: Keep only the first ``limit`` candidates per kernel (smoke tests).
  :param write: Store the winners (``False``: only report).
  :param log: Progress printer (``None`` silences it).
  :returns: A :class:`TuneReport`; ``report.table()`` renders the results.
  """

  log = log or (lambda *_: None)
  t_start = time.time()
  weights = _normalize(shapes)
  for s in weights:
    check_shape(s)
  if not weights:
    raise ValueError("no shapes to tune")
  sig = device_signature()
  if sig is None:
    raise RuntimeError("autotuning needs a CUDA device")
  busy = _other_gpu_processes()
  if busy:
    log(f"warning: other GPU processes {busy} share the memory bandwidth and disturb timings")
  groups: dict[tuple, list[SVDQShape]] = {}
  for s in sorted(weights):
    groups.setdefault((s.m, s.k, s.rank), []).append(s)
  gcands = {s: gemm_candidates(s, quick)[:limit] for s in weights}
  qcands = {g: quant_candidates(*g, quick=quick)[:limit] for g in groups}
  tasks = [("gemm", _gemm_args(s), c) for s, cs in gcands.items() for c in cs]
  tasks += [("quant", _quant_args(*g), c) for g, cs in qcands.items() for c in cs]
  precompile(tasks, default_jobs() if jobs is None else jobs, log)

  gen = torch.Generator().manual_seed(0)
  results: list[ShapeResult] = []
  entries: dict[str, dict] = {}
  meta: dict[str, dict] = {}
  for (m, k, rank), members in groups.items():
    gr = _tune_group(m, k, rank, members, weights, gcands, qcands[(m, k, rank)], layers, trials,
                     gen, log)
    results += gr[0]
    entries.update(gr[1])
    meta.update(gr[2])
    torch.cuda.empty_cache()

  path = None
  if write:
    path = Path(out) if out is not None else user_config_path()
    write_table(path, entries, meta, sig)
    if out is not None:
      register_configs(path)
    reload_configs()
    log(f"\nwrote {len(entries)} entries to {path}")
  report = TuneReport(results, path, time.time() - t_start)
  log(report.table())
  log(f"tuned {len(results)} shapes in {report.seconds:.0f} s")
  return report


def _tune_group(m, k, rank, members, weights, gcands, qcands, layers, trials, gen, log):
  """Tune one producer shape ``(m, k, rank)`` and the GEMM shapes that consume it."""

  per_layer = _Producer.bytes_per_layer(m, k, rank) + max(_Gemm.bytes_per_layer(s) for s in members)
  nl = _layers_for(per_layer, min(_gemm_weight_bytes(s) for s in members), layers)
  log(f"\n== producer {m}x{k}:r{rank}, GEMM N = {[s.n for s in members]} ({nl} layers)")
  prod = _Producer(m, k, rank, nl, gen)
  qtask = lambda c: ("quant", _quant_args(m, k, rank), c)  # noqa: E731
  q0 = qcands[0]
  q_rejected: list[str] = []
  qkernels = []
  for c in qcands:
    qk = _try_build(qtask(c), q_rejected, "quant")
    if qk is None and c is q0:
      raise RuntimeError(f"the default producer config does not build for {m}x{k}:r{rank}: "
                         f"{q_rejected[-1]}")
    if qk is not None:
      qkernels.append((c, qk))
  qk0 = qkernels[0][1]
  rejected = {s: [] for s in members}
  ranked: dict[SVDQShape, list[tuple[float, dict]]] = {}
  ref_out: dict[SVDQShape, torch.Tensor] = {}
  ref_q = None
  calls: dict[SVDQShape, int] = {}

  # ---- 1. GEMM candidates, default producer ---------------------------------------------------
  for s in members:
    g = _Gemm(s, nl, gen)
    cfgs, fns = [], []
    for idx, c in enumerate(gcands[s]):
      gk = _try_build(("gemm", _gemm_args(s), c), rejected[s], "gemm")
      if gk is None:
        if idx == 0:
          raise RuntimeError(f"the default GEMM config does not build for {s}: {rejected[s][-1]}")
        continue
      run, run0 = _pair_runner(prod, g, qk0, gk, q0)
      run0()
      torch.cuda.synchronize()
      if idx == 0:  # default pair: the reference, itself checked against PyTorch
        err = _reference_check(prod, g)
        if not err < 2e-2:
          raise RuntimeError(f"the default kernels disagree with the PyTorch reference for {s} "
                             f"(rel L2 {err:.2e})")
        ref_out[s] = g.out[0].clone()
        if ref_q is None:
          ref_q = tuple(t.clone() for t in prod.outs[0])
      elif not _rel_l2(g.out[0], ref_out[s]) <= 1e-3:
        rejected[s].append(f"gemm {c}: output differs from the default config")
        continue
      cfgs.append(c)
      fns.append(run)
    calls[s] = _calls(fns[0], nl)
    times = _median_us(fns, calls[s], trials)
    ranked[s] = sorted(zip(times, cfgs), key=lambda tc: tc[0])
    log(
      f"  GEMM {s}: {len(cfgs)} configs, default {times[0]:.1f} us, best {ranked[s][0][0]:.1f} us")
    del g

  # ---- 2. producer candidates with each shape's best GEMM (weighted over the shapes) ----------
  qtime: dict[str, float] = {}
  qvalid: dict[str, int] = {}
  for s in members:
    g = _Gemm(s, nl, gen)
    gk = _build(("gemm", _gemm_args(s), ranked[s][0][1]))
    cfgs, fns = [], []
    for c, qk in qkernels:
      run, run0 = _pair_runner(prod, g, qk, gk, c)
      run0()
      torch.cuda.synchronize()
      qa, asc, la = prod.outs[0]
      same = (torch.equal(qa, ref_q[0]) and torch.equal(asc, ref_q[1])
              and (not rank or _rel_l2(la, ref_q[2]) <= 1e-2))
      if not same:
        q_rejected.append(f"quant {c} ({s}): outputs differ from the default config")
        continue
      cfgs.append(c)
      fns.append(run)
    for c, t in zip(cfgs, _median_us(fns, calls[s], trials)):
      qtime[_key(c)] = qtime.get(_key(c), 0.0) + weights[s] * t
      qvalid[_key(c)] = qvalid.get(_key(c), 0) + 1
    del g
  ok = [c for c, _ in qkernels if qvalid.get(_key(c)) == len(members)]
  best_q = min(ok, key=lambda c: qtime[_key(c)])
  qk_best = dict((_key(c), qk) for c, qk in qkernels)[_key(best_q)]
  log(f"  producer: {len(ok)} configs, best {best_q} "
      f"({qtime[_key(q0)] / qtime[_key(best_q)]:.3f}x vs default, weighted)")

  # ---- 3. final: default pair vs top GEMMs under the default and the chosen producer ----------
  families = [("default", q0, qk0)] + ([("tuned", best_q, qk_best)] if best_q is not q0 else [])
  final: dict[SVDQShape, dict] = {}
  for s in members:
    g = _Gemm(s, nl, gen)
    g0 = gcands[s][0]
    top = _dedupe([g0] + [c for _, c in ranked[s][:3]])
    labels, fns = [], []
    for fam, qc, qk in families:
      for c in top:
        labels.append((fam, c))
        fns.append(_pair_runner(prod, g, qk, _build(("gemm", _gemm_args(s), c)), qc)[0])
    times = _median_us(fns, calls[s], trials)
    final[s] = {"ref": times[0]}  # the heuristic pair (default producer, default GEMM)
    for (fam, c), t in zip(labels, times):
      if fam not in final[s] or t < final[s][fam][0]:
        final[s][fam] = (t, c)
    del g
  total = {fam: sum(weights[s] * final[s][fam][0] for s in members) for fam, _, _ in families}
  fam = min(total, key=total.get)
  q_use = q0 if fam == "default" else best_q
  results, entries, meta = [], {}, {}
  for s in members:
    t_best, g_best = final[s][fam]
    t_def = final[s]["ref"]
    results.append(
      ShapeResult(s, weights[s], t_def, t_best, g_best, q_use, len(ranked[s]), len(ok),
                  rejected[s] + q_rejected))
    key = config_key("gemm", s.n, s.k, s.rank, s.m)
    entries[key] = g_best
    meta[key] = {"us": t_best, "default_us": t_def}
    log(f"  {s}: default {t_def:.1f} us -> tuned {t_best:.1f} us ({t_def / t_best:.3f}x)")
  key = config_key("quant", 0, k, rank, m)
  entries[key] = q_use
  meta[key] = {
    "us": total[fam],
    "default_us": sum(weights[s] * final[s]["ref"] for s in members),
    "weighted_over": [str(s) for s in members]
  }
  return results, entries, meta


def _calls(fn, layers: int, target_us: float = 3000.0) -> int:
  """Calls per CUDA graph: whole passes over the layers, ~``target_us`` per replay."""

  t = _median_us([fn], layers, 1)[0]
  passes = max(1, math.ceil(target_us / max(t * layers, 1e-3)))
  return layers * min(passes, 64)


def write_table(path: Path, entries: dict, meta: dict, sig: dict) -> None:
  """Merge ``entries`` into the table at ``path`` (created if needed) and write it atomically."""

  path = Path(path)
  data = {}
  if path.is_file():
    try:
      data = json.loads(path.read_text())
    except Exception:
      data = {}
    old_dev = data.get("device")
    if data and not device_matches(old_dev if isinstance(old_dev, dict) else None, sig):
      raise RuntimeError(f"{path} was tuned on another GPU ({old_dev}); use another --out file")
  configs = dict(data.get("configs", {}))
  results = dict(data.get("results", {}))
  stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
  for key, cfg in entries.items():
    configs[key] = cfg
    results[key] = dict(meta.get(key, {}), tuned_at=stamp)
  table = {
    "version": FORMAT_VERSION,
    "device": sig,
    "note": "cache_dit.kernels._tilelang.autotune: end-to-end producer + GEMM timing; "
    "keys kind|N|K|rank|M (M = token count the entry was tuned at)",
    "configs": dict(sorted(configs.items())),
    "results": dict(sorted(results.items())),
  }
  path.parent.mkdir(parents=True, exist_ok=True)
  tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
  tmp.write_text(json.dumps(table, indent=2) + "\n")
  os.replace(tmp, path)


def _other_gpu_processes() -> list[int]:
  try:
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                         capture_output=True,
                         text=True,
                         timeout=10).stdout
  except Exception:
    return []
  return [int(p) for p in out.split() if p.strip().isdigit() and int(p) != os.getpid()]


def show(shapes) -> str:
  """Which config each shape uses now (tuned entry or heuristic), as a markdown table."""

  lines = ["| shape | GEMM config | source | producer config | source |", "|---|---|---|---|---|"]
  for s in sorted(_normalize(shapes)):
    lines.append(
      f"| {s} | {gemm_config(s.m, s.n, s.k, s.rank)} | "
      f"{config_source('gemm', s.m, s.n, s.k, s.rank)} | "
      f"{quant_config(s.m, s.k, s.rank)} | {config_source('quant', s.m, 0, s.k, s.rank)} |")
  return "\n".join(lines)


# ----------------------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> None:
  parser = argparse.ArgumentParser(
    prog="cache-dit-svdq-autotune",
    description="Autotune the TileLang SVDQ W4A4 NVFP4 kernels for given shapes on this GPU.")
  parser.add_argument("--shape",
                      action="append",
                      default=[],
                      help="MxNxK or MxNxK:rank, repeatable")
  parser.add_argument("--rank", type=int, default=None, help="rank of --shape entries without one")
  parser.add_argument("--shapes-file",
                      action="append",
                      default=[],
                      help="JSON from record_shapes().save() (weights = launch counts)")
  parser.add_argument("--no-bias", action="store_true", help="--shape GEMMs have no bias")
  parser.add_argument("--out",
                      default=None,
                      help=f"table to update (default: {user_config_path()})")
  parser.add_argument("--quick", action="store_true", help="smaller candidate sets")
  parser.add_argument("--jobs", type=int, default=None, help="parallel compile processes")
  parser.add_argument("--trials", type=int, default=5)
  parser.add_argument("--layers", type=int, default=None)
  parser.add_argument("--limit", type=int, default=None, help="max candidates per kernel")
  parser.add_argument("--no-write", action="store_true", help="only report")
  parser.add_argument("--show", action="store_true", help="print the configs in use and exit")
  parser.add_argument("--list", action="store_true", help="print the active tuned entries and exit")
  args = parser.parse_args(argv)
  if args.out:
    register_configs(args.out)
  if args.list:
    for key, cfg in sorted(tuned_entries().items()):
      print(f"{key}: {cfg}")
    return
  shapes: dict[SVDQShape, int] = {}
  for text in args.shape:
    s = parse_shape(text, args.rank)
    if args.no_bias:
      s = s._replace(has_bias=False)
    shapes[s] = shapes.get(s, 0) + 1
  for path in args.shapes_file:
    for s, c in load_shapes(path).items():
      shapes[s] = shapes.get(s, 0) + c
  if not shapes:
    parser.error("give --shape and/or --shapes-file")
  if args.show:
    print(show(shapes))
    return
  torch.set_grad_enabled(False)
  tune(shapes,
       out=args.out,
       quick=args.quick,
       jobs=args.jobs,
       trials=args.trials,
       layers=args.layers,
       limit=args.limit,
       write=not args.no_write)


__all__ = [
  "SVDQShape", "ShapeRecorder", "record_shapes", "parse_shape", "load_shapes", "check_shape",
  "gemm_candidates", "quant_candidates", "precompile", "tune", "TuneReport", "ShapeResult",
  "write_table", "show", "main", "read_config_file", "register_configs", "user_config_path"
]

if __name__ == "__main__":
  main(sys.argv[1:])
