"""Robust timing helpers for Jetson Thor (shared CPU/GPU LPDDR5X: other processes perturb DRAM).

* configurations are interleaved round-robin over several trials and the median is reported;
* each trial replays a CUDA graph of ``iters`` launches (no host launch jitter);
* other GPU compute processes are detected and reported (timings taken under contention are
  flagged, not silently mixed in).
"""

from __future__ import annotations

import os
import statistics
import subprocess
from collections.abc import Callable

import torch


def other_gpu_processes() -> list[int]:
  """PIDs of other processes holding a CUDA context on the GPU (best effort)."""

  try:
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                         capture_output=True,
                         text=True,
                         timeout=10).stdout
  except Exception:  # pragma: no cover - nvidia-smi missing
    return []
  return [int(p) for p in out.split() if p.strip().isdigit() and int(p) != os.getpid()]


def _graph(fn: Callable[[], None], iters: int) -> torch.cuda.CUDAGraph:
  stream = torch.cuda.Stream()
  stream.wait_stream(torch.cuda.current_stream())
  with torch.cuda.stream(stream):
    for _ in range(2):
      fn()
  torch.cuda.current_stream().wait_stream(stream)
  torch.cuda.synchronize()
  g = torch.cuda.CUDAGraph()
  with torch.cuda.graph(g, stream=stream):
    for _ in range(iters):
      fn()
  torch.cuda.synchronize()
  return g


def bench_interleaved(fns: dict[str, Callable[[], None]],
                      *,
                      iters: int = 20,
                      trials: int = 7,
                      use_graph: bool = True) -> dict[str, float]:
  """Median per-call time in microseconds of every callable, measured interleaved.

  :param fns: Name -> zero-argument callable launching the work on the current stream.
  :param iters: Calls per timed trial.
  :param trials: Trials per callable (round-robin across callables); the median is returned.
  :param use_graph: Replay a CUDA graph of the ``iters`` calls (falls back to eager on failure).
  :returns: Name -> median microseconds per call.
  """

  runners = {}
  for name, fn in fns.items():
    runner = None
    if use_graph:
      try:
        g = _graph(fn, iters)
        runner = g.replay
      except Exception:  # pragma: no cover - capture unsupported for this callable
        torch.cuda.synchronize()
        runner = None
    if runner is None:

      def runner(fn=fn):
        for _ in range(iters):
          fn()

    runners[name] = runner
  for runner in runners.values():  # warm-up
    runner()
  torch.cuda.synchronize()
  samples: dict[str, list[float]] = {k: [] for k in fns}
  start = torch.cuda.Event(enable_timing=True)
  end = torch.cuda.Event(enable_timing=True)
  for _ in range(trials):
    for name, runner in runners.items():
      start.record()
      runner()
      end.record()
      end.synchronize()
      samples[name].append(start.elapsed_time(end) * 1000.0 / iters)
  return {k: statistics.median(v) for k, v in samples.items()}
