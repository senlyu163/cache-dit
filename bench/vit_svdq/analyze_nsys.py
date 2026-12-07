"""Per-kernel breakdown of the nsys traces written by ``profile_bs1.py graph <config>``.

Usage: python bench/vit_svdq/analyze_nsys.py .tmp/nsys/bf16.nsys-rep .tmp/nsys/svdq_r32.nsys-rep ...

For every config: kernels per forward, GPU span of one forward (first kernel start -> last kernel
end), busy time (union of kernel intervals), idle time between kernels, time per kernel class, and
per linear layer type (qkv / proj / fc1 / fc2 / head) the time of the kernels that implement it
(BF16: the cuBLAS GEMM; SVDQ: activation quantizer + fused W4A4 GEMM). Medians over the replays.
Writes ``<trace>.breakdown.json`` next to each trace.
"""
import json
import os
import sqlite3
import subprocess
import sys

import numpy as np

LIN_TYPES = ["qkv", "proj", "fc1", "fc2"]
LINEAR_CLASSES = ("gemm", "svdq_quant", "svdq_gemm")


def classify(name: str) -> str:
  n = name.lower()
  if "quantize_w4a4" in n:
    return "svdq_quant"
  if "gemm_w4a4" in n:
    return "svdq_gemm"
  if any(s in n for s in ("fmha", "flash", "attention", "attn", "sdpa")):
    return "attention"
  # cuDNN implicit-GEMM convolutions carry "gemm" in their names: test conv patterns first
  if any(s in n for s in ("conv", "fprop", "implicit", "im2col", "cudnn")):
    return "conv"
  if any(s in n for s in ("gemm", "nvjet", "cutlass", "xmma", "cublas", "splitk", "sgemm", "matmul")):
    return "gemm"
  if "layer_norm" in n or "layernorm" in n:
    return "layernorm"
  if "gelu" in n:
    return "gelu"
  if "triton" in n:
    return "triton_fused"
  return "elementwise/other"


def load(path: str):
  if path.endswith(".nsys-rep"):
    sq = path[:-len(".nsys-rep")] + ".sqlite"
    if not os.path.exists(sq) or os.path.getmtime(sq) < os.path.getmtime(path):
      subprocess.check_call(["nsys", "export", "-t", "sqlite", "-f", "true", "-o", sq, path],
                            stdout=subprocess.DEVNULL)
    path = sq
  con = sqlite3.connect(path)
  q = ("SELECT k.start, k.end, s.value, d.value, k.gridX, k.gridY, k.gridZ, k.blockX "
       "FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id = k.shortName "
       "JOIN StringIds d ON d.id = k.demangledName ORDER BY k.start")
  return con.execute(q).fetchall()


def union_length(iv):
  total, cur_s, cur_e = 0, None, None
  for s, e in sorted(iv):
    if cur_e is None or s > cur_e:
      if cur_e is not None:
        total += cur_e - cur_s
      cur_s, cur_e = s, e
    else:
      cur_e = max(cur_e, e)
  return total + (cur_e - cur_s if cur_e is not None else 0)


def analyze(path: str, iters: int | None = None):
  rows = load(path)
  names = [r[2] for r in rows]
  # the forward's kernel sequence repeats: find its length (number of kernels per forward)
  per = None
  for p in range(10, len(rows) // 2 + 1):
    if len(rows) % p == 0 and names[:p] == names[p:2 * p] and names == names[:p] * (len(rows) // p):
      per = p
      break
  assert per is not None, f"{path}: no repeating kernel sequence among {len(rows)} kernels"
  reps = [rows[i:i + per] for i in range(0, len(rows), per)]
  cls = [classify(r[3]) for r in reps[0]]
  # linear layers = maximal runs of consecutive GEMM-class kernels
  runs, cur = [], []
  for i, c in enumerate(cls):
    if c in LINEAR_CLASSES:
      cur.append(i)
    elif cur:
      runs.append(cur)
      cur = []
  if cur:
    runs.append(cur)
  if len(runs) != 49:
    for i, r in enumerate(reps[0][:40]):
      print(f"  {i:3d} {cls[i]:18s} {r[2][:90]}", file=sys.stderr)
    raise AssertionError(f"{path}: expected 48 block linears + head, found {len(runs)} GEMM runs")
  lin_of = {}
  for j, run in enumerate(runs):
    for i in run:
      lin_of[i] = "head" if j == 48 else LIN_TYPES[j % 4]

  span, busy, nonlin, by_cls, by_lin, by_lin_kernel = [], [], [], {}, {}, {}
  for rep in reps:
    span.append((rep[-1][1] - rep[0][0]) / 1e3)
    busy.append(union_length([(r[0], r[1]) for r in rep]) / 1e3)
    acc_c, acc_l, acc_lk, acc_nl = {}, {}, {}, 0.0
    for i, r in enumerate(rep):
      d = (r[1] - r[0]) / 1e3
      acc_c[cls[i]] = acc_c.get(cls[i], 0) + d
      if i in lin_of:
        acc_l[lin_of[i]] = acc_l.get(lin_of[i], 0) + d
        key = (lin_of[i], cls[i])
        acc_lk[key] = acc_lk.get(key, 0) + d
      else:
        acc_nl += d
    nonlin.append(acc_nl)
    for k, v in acc_c.items():
      by_cls.setdefault(k, []).append(v)
    for k, v in acc_l.items():
      by_lin.setdefault(k, []).append(v)
    for k, v in acc_lk.items():
      by_lin_kernel.setdefault(k, []).append(v)
  calls = {t: (12 if t != "head" else 1) for t in LIN_TYPES + ["head"]}
  med = lambda v: float(np.median(v))  # noqa: E731
  out = {
    "trace": path,
    "replays": len(reps),
    "kernels_per_forward": per,
    "kernels_per_forward_by_class": {c: cls.count(c) for c in sorted(set(cls))},
    "span_us": med(span),
    "busy_us": med(busy),
    "idle_us": med(np.array(span) - np.array(busy)),
    "class_us": {k: med(v) for k, v in sorted(by_cls.items())},
    "linear_total_us": {k: med(v) for k, v in by_lin.items()},
    "linear_per_call_us": {k: med(v) / calls[k] for k, v in by_lin.items()},
    "linear_kernel_per_call_us": {f"{k[0]}:{k[1]}": med(v) / calls[k[0]]
                                  for k, v in sorted(by_lin_kernel.items())},
    "kernel_names": {c: sorted({reps[0][i][2] for i in range(per) if cls[i] == c})
                     for c in sorted(set(cls))},
    "grids": {f"{lin_of[i]}:{cls[i]}": [reps[0][i][4], reps[0][i][5], reps[0][i][6], reps[0][i][7]]
              for i in sorted(lin_of) if i < 16},
  }
  out["linear_sum_us"] = sum(out["linear_total_us"].values())
  out["non_linear_sum_us"] = med(nonlin)
  out["kernel_sum_us"] = out["linear_sum_us"] + out["non_linear_sum_us"]
  with open(path.rsplit(".", 1)[0] + ".breakdown.json", "w") as f:
    json.dump(out, f, indent=1)
  return out


if __name__ == "__main__":
  for p in sys.argv[1:]:
    o = analyze(p)
    print(json.dumps(o, indent=1))
