"""SVDQuant W4A4 NVFP4 on Jetson Thor: TileLang tcgen05 kernels vs the CUTLASS / CuTe baselines.

Every SVDQ layer comes from the project's PTQ path (``_quantize_svdq_w4a4_layer`` on a random BF16
``nn.Linear``), so all implementations consume the same quantized weights. ``--layers`` independent
copies (own weights, own input) are cycled through, so like in a real network every call sees
weights and activations that are not L2 resident.

Rows (the project's CuTe / CUTLASS NVFP4 GEMMs are SM120 ``mma.sync`` kernels that do not run on
Thor's sm_110a, so the CUTLASS rows use the stock CUTLASS SM100 tcgen05 block-scaled GEMM):

* ``tilelang-quant`` / ``tilelang-gemm`` / ``tilelang-e2e``: this work (producer, fused GEMM);
* ``cute-quant``: the project's hand-written CuTe producer (``csrc/kernels/svdq/cute/fp4/
  quantize``) built for sm_110a with its architecture guard relaxed;
* ``cutlass-gemm``: CUTLASS SM100 NVFP4 GEMM (best tile/cluster variant), main GEMM only, no
  LoRA / wcscales / bias -- a lower bound for any design that does not fuse them;
* ``cutlass-svdq``: the full SVDQ contract with CUTLASS: cuBLAS BF16 LoRA-up GEMM + CUTLASS
  NVFP4 GEMM with an EVT epilogue (per-column wcscales, bias, + C);
* ``cute+cutlass-e2e``: ``cute-quant`` followed by ``cutlass-svdq`` (the hand-written pipeline);
* ``cublaslt-gemm``: ``torch._scaled_mm`` NVFP4 (cuBLASLt), main GEMM only;
* ``bf16-linear``: the unquantized layer (cuBLAS).

Timing: one CUDA graph per row (``--reps`` passes over the layers), graphs replayed round-robin
for ``--trials`` rounds, median per call. The script waits for the GPU to be idle (Thor shares
LPDDR5X between CPU and GPU; other GPU processes disturb DRAM-bound kernels).

Usage::

  PYTHONPATH=src python bench/kernels/tilelang/bench_svdq_tilelang_thor.py \\
      --shape 4096x3072x3072 --shape 4096x12288x3072 --rank 32 --json .tmp/svdq_thor.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _bench_util import _graph, other_gpu_processes  # noqa: E402

DEFAULT_SHAPES = (
  "1024x3072x3072",
  "4096x3072x3072",
  "4096x9216x3072",
  "4096x12288x3072",
  "4096x3072x12288",
  "4608x3072x3072",
)


def _wait_idle(timeout_s: float) -> list[int]:
  t0 = time.time()
  busy = other_gpu_processes()
  while busy and time.time() - t0 < timeout_s:
    time.sleep(5)
    busy = other_gpu_processes()
  return busy


def _make_layer(n: int, k: int, rank: int, dev: str):
  from cache_dit.quantization.svdquant import SVDQW4A4Linear, _quantize_svdq_w4a4_layer

  torch.manual_seed(1234)
  lin = nn.Linear(k, n, bias=True).to(dev, torch.bfloat16)
  calib = torch.randn(256, k, device=dev, dtype=torch.bfloat16)
  sd = _quantize_svdq_w4a4_layer(lin,
                                 calib,
                                 rank=rank,
                                 precision="nvfp4",
                                 torch_dtype=torch.bfloat16,
                                 device=dev,
                                 return_state_dict=True)
  mod = SVDQW4A4Linear(k,
                       n,
                       rank=rank,
                       bias=True,
                       precision="nvfp4",
                       runtime_kernel="tilelang",
                       torch_dtype=torch.bfloat16,
                       device=dev)
  mod.load_state_dict(sd)
  return lin, mod


def _clone_pack(pack):
  import dataclasses

  return dataclasses.replace(
    pack, **{
      f.name: getattr(pack, f.name).clone()
      for f in dataclasses.fields(pack) if isinstance(getattr(pack, f.name), torch.Tensor)
    })


def _fp32_reference(x, mod):
  from cache_dit.kernels._tilelang import _layouts as L
  from cache_dit.kernels._tilelang import _reference as ref
  from cache_dit.quantization.svdquant.packing import convert_svdq_nvfp4_pack_to_cute

  n, k = mod.out_features, mod.in_features
  q, ws, up, down, b, wcs, sm = convert_svdq_nvfp4_pack_to_cute(mod.qweight, mod.wscales,
                                                                mod.proj_up, mod.proj_down,
                                                                mod.bias, mod.wcscales,
                                                                mod.smooth_factor)
  w_deq = ref.dequant_nvfp4(L.unpack_nibbles(q), L.unpack_sf_atoms(ws, n, k // 16))
  ac, asf = ref.quantize_nvfp4_ref(x, sm)
  return ref.svdq_gemm_ref(ref.dequant_nvfp4(ac, asf), w_deq, ref.lora_down_ref(x, down), up, b,
                           wcs, 1.0)


def _time_rows(fns: dict, calls_per_graph: int, trials: int) -> dict:
  graphs = {name: _graph(fn, calls_per_graph) for name, fn in fns.items()}
  for g in graphs.values():
    g.replay()
  torch.cuda.synchronize()
  samples = {name: [] for name in graphs}
  start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
  for _ in range(trials):
    for name, g in graphs.items():
      start.record()
      g.replay()
      end.record()
      end.synchronize()
      samples[name].append(start.elapsed_time(end) * 1000.0 / calls_per_graph)
  return {name: statistics.median(v) for name, v in samples.items()}


class _Cycle:
  """Round-robin over the per-layer argument tuples of one benchmark row."""

  def __init__(self, n: int):
    self.n, self.i = n, 0

  def next(self) -> int:
    i = self.i % self.n
    self.i += 1
    return i


def bench_shape(m, n, k, rank, args) -> dict:
  from cache_dit.kernels._tilelang import _layouts as L
  from cache_dit.kernels._tilelang import _reference as ref
  from cache_dit.kernels._tilelang import svdq as tl
  from cache_dit.quantization.svdquant.packing import convert_svdq_nvfp4_pack_to_cute

  dev = "cuda"
  nl = args.layers
  lin, mod = _make_layer(n, k, rank, dev)
  pack0 = mod._get_tilelang_pack()
  packs = [pack0] + [_clone_pack(pack0) for _ in range(nl - 1)]
  xs = [torch.randn(m, k, device=dev, dtype=torch.bfloat16) for _ in range(nl)]
  ws = [lin.weight.detach().clone() for _ in range(nl)]
  bs = [lin.bias.detach().clone() for _ in range(nl)]
  flops = 2.0 * m * n * k
  res = {"shape": f"{m}x{n}x{k}", "rank": rank, "layers": nl, "rows": {}, "accuracy": {}}

  with torch.no_grad():
    quant = [tl.svdq_quantize_w4a4_tilelang(xs[i], packs[i]) for i in range(nl)]
    y_tl = tl.svdq_gemm_w4a4_tilelang(*quant[0], packs[0])
    y_ref = _fp32_reference(xs[0], mod)
    y_bf = lin(xs[0])
  res["accuracy"]["tilelang_vs_fp32ref"] = ref.error_metrics(y_tl, y_ref)
  res["accuracy"]["tilelang_vs_bf16"] = ref.error_metrics(y_tl, y_bf)

  cyc = {}

  def row(name, fn):
    c = cyc.setdefault(name, _Cycle(nl))
    return lambda: fn(c.next())

  # Every row writes into its own preallocated per-layer buffers (no allocator reuse: a buffer
  # rewritten by the very next call would hide its DRAM write-back).
  qbufs = [tl.alloc_quant_outputs(m, k, packs[0].rank_pad if rank else 0, dev) for _ in range(nl)]
  ebufs = [tl.alloc_quant_outputs(m, k, packs[0].rank_pad if rank else 0, dev) for _ in range(nl)]
  touts = [torch.empty(m, n, dtype=torch.bfloat16, device=dev) for _ in range(nl)]
  eouts = [torch.empty(m, n, dtype=torch.bfloat16, device=dev) for _ in range(nl)]
  bouts = [torch.empty(m, n, dtype=torch.bfloat16, device=dev) for _ in range(nl)]

  def tl_e2e(i):
    q = tl.svdq_quantize_w4a4_tilelang(xs[i], packs[i], out=ebufs[i])
    tl.svdq_gemm_w4a4_tilelang(*q, packs[i], out=eouts[i])

  fns = {
    "tilelang-quant":
    row("tilelang-quant", lambda i: tl.svdq_quantize_w4a4_tilelang(xs[i], packs[i], out=qbufs[i])),
    "tilelang-gemm":
    row("tilelang-gemm", lambda i: tl.svdq_gemm_w4a4_tilelang(*quant[i], packs[i], out=touts[i])),
    "tilelang-e2e":
    row("tilelang-e2e", tl_e2e),
    "bf16-linear":
    row("bf16-linear", lambda i: torch.addmm(bs[i], xs[i], ws[i].t(), out=bouts[i])),
  }
  names = {}
  # Row-major operands of the CUTLASS / cuBLASLt baselines.
  tiled = L.codes_tiled(k)
  qa_rm = [
    L.untile_codes(q[0].as_strided((L.ceil_div(m, 128) * 128, k // 2),
                                   (k // 2, 1)), m) if tiled else q[0] for q in quant
  ]
  w_rm = [L.untile_codes(p.qweight, n) if tiled else p.qweight for p in packs]
  a4 = [q.view(torch.float4_e2m1fn_x2) for q in qa_rm]
  w4 = [w.view(torch.float4_e2m1fn_x2) for w in w_rm]
  sa = [q[1].view(torch.float8_e4m3fn) for q in quant]
  sb = [p.wscales.view(torch.float8_e4m3fn) for p in packs]
  fns["cublaslt-gemm"] = row(
    "cublaslt-gemm", lambda i: torch._scaled_mm(
      a4[i], w4[i].t(), sa[i], sb[i], out_dtype=torch.bfloat16, out=bouts[i]))
  if not args.skip_cute:
    import cute_baseline as cq

    _, _, up_cute, down_cute, _, _, sm_cute = convert_svdq_nvfp4_pack_to_cute(
      mod.qweight, mod.wscales, mod.proj_up, mod.proj_down, mod.bias, mod.wcscales,
      mod.smooth_factor)
    m_pad = L.ceil_div(m, 256) * 256  # the CuTe producer needs M % 256 == 0
    xs_pad = [F.pad(x, (0, 0, 0, m_pad - m)) if m_pad != m else x for x in xs]
    cute_out = [cq.alloc_outputs(m_pad, k, rank) for _ in range(nl)]
    downs = [down_cute.contiguous() for _ in range(nl)]
    fns["cute-quant"] = row("cute-quant",
                            lambda i: cq.cute_quantize(xs_pad[i], sm_cute, downs[i], cute_out[i]))
  if not args.skip_cutlass:
    import cutlass_baseline as cb

    _, _, up, _, b, wcs, _ = convert_svdq_nvfp4_pack_to_cute(mod.qweight, mod.wscales, mod.proj_up,
                                                             mod.proj_down, mod.bias, mod.wcscales,
                                                             mod.smooth_factor)
    wcs32 = wcs.float().contiguous()
    outs = [torch.empty(m, n, dtype=torch.bfloat16, device=dev) for _ in range(nl)]
    lora_outs = [torch.empty(m, n, dtype=torch.bfloat16, device=dev) for _ in range(nl)]
    ups = [up.clone() for _ in range(nl)]
    las = [q[2][:, :rank] for q in quant]

    def plain(v, i):
      cb.cutlass_nvfp4_gemm(qa_rm[i], quant[i][1], w_rm[i], packs[i].wscales, outs[i], v)

    def svdq(v, i):
      cb.svdq_cutlass_gemm(qa_rm[i], quant[i][1], w_rm[i], packs[i].wscales, las[i], ups[i], wcs32,
                           b, outs[i], lora_outs[i], v)

    best = {}
    for kind, fn in (("cutlass-gemm", plain), ("cutlass-svdq", svdq)):
      t = _time_rows(
        {
          str(v): row(f"{kind}{v}", lambda i, v=v, fn=fn: fn(v, i))
          for v in range(cb.num_variants())
        }, nl, 3)
      best[kind] = int(min(t, key=t.get))
      names[kind] = cb.variant_name(best[kind])
      fns[kind] = row(kind, lambda i, v=best[kind], fn=fn: fn(v, i))
    if not args.skip_cute:
      fns["cute+cutlass-e2e"] = row(
        "cute+cutlass-e2e", lambda i: (cq.cute_quantize(xs_pad[i], sm_cute, downs[i], cute_out[i]),
                                       svdq(best["cutlass-svdq"], i)))
    with torch.no_grad():
      svdq(best["cutlass-svdq"], 0)
      torch.cuda.synchronize()
      res["accuracy"]["cutlass-svdq_vs_fp32ref"] = ref.error_metrics(outs[0], y_ref)
      res["accuracy"]["tilelang_vs_cutlass-svdq"] = ref.error_metrics(y_tl, outs[0])

  busy = _wait_idle(args.wait_idle)
  t = _time_rows(fns, nl * args.reps, args.trials)
  busy = busy or other_gpu_processes()
  for k_, v in t.items():
    res["rows"][k_] = {"us": v}
    if k_ not in ("tilelang-quant", "cute-quant"):
      res["rows"][k_]["tflops"] = flops / v / 1e6
    if k_ in names:
      res["rows"][k_]["variant"] = names[k_]
  res["contended"] = bool(busy)
  return res


def _fmt_table(results: list[dict]) -> str:
  lines = []
  for r in results:
    lines.append(f"\n### NVFP4 {r['shape']} rank={r['rank']} layers={r['layers']}"
                 f"{'  (GPU CONTENDED)' if r.get('contended') else ''}\n")
    lines.append("| impl | us | TFLOPS | note |")
    lines.append("|---|---:|---:|---|")
    for k_, row in sorted(r["rows"].items(), key=lambda kv: kv[1]["us"]):
      tf = f"{row['tflops']:.1f}" if "tflops" in row else ""
      lines.append(f"| {k_} | {row['us']:.1f} | {tf} | {row.get('variant', '')} |")
    lines.append("\n| accuracy | rel_l2 | cosine | max_abs |")
    lines.append("|---|---:|---:|---:|")
    for k_, e in r["accuracy"].items():
      lines.append(f"| {k_} | {e['rel_l2']:.3e} | {e['cosine']:.6f} | {e['max_abs']:.3e} |")
  return "\n".join(lines)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--shape", action="append", default=None, help="MxNxK, repeatable")
  parser.add_argument("--rank", action="append", type=int, default=None)
  parser.add_argument("--layers", type=int, default=4, help="independent layers cycled through")
  parser.add_argument("--reps", type=int, default=3, help="passes over the layers per graph")
  parser.add_argument("--trials", type=int, default=7)
  parser.add_argument("--wait-idle", type=float, default=600.0, help="seconds to wait for idle GPU")
  parser.add_argument("--skip-cutlass", action="store_true")
  parser.add_argument("--skip-cute", action="store_true")
  parser.add_argument("--json", type=str, default=None)
  args = parser.parse_args()
  torch.set_grad_enabled(False)
  shapes = args.shape or list(DEFAULT_SHAPES)
  ranks = args.rank or [32]
  results = []
  for shape in shapes:
    m, n, k = (int(v) for v in shape.lower().split("x"))
    for rank in ranks:
      r = bench_shape(m, n, k, rank, args)
      results.append(r)
      print(_fmt_table([r]), flush=True)
  if args.json:
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    meta = {
      "device": torch.cuda.get_device_name(),
      "capability": torch.cuda.get_device_capability(),
      "sms": torch.cuda.get_device_properties(0).multi_processor_count,
      "torch": torch.__version__,
    }
    Path(args.json).write_text(json.dumps({"meta": meta, "results": results}, indent=2))
    print(f"\nwrote {args.json}")


if __name__ == "__main__":
  main()
