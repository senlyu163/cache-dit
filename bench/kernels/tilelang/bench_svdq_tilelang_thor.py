"""SVDQuant W4A4 on Jetson Thor: TileLang tcgen05 kernels vs CUTLASS / cuBLASLt / native kernels.

Every SVDQ layer is produced by the project's own PTQ path (``quantize_linear_svdq_w4a4`` on a
random BF16 ``nn.Linear``), so all implementations consume the same quantized weights.

NVFP4 rows (the project's CuTe NVFP4 kernel is SM120-only and traps on Thor's sm_110):

* ``tilelang-quant`` / ``tilelang-gemm`` / ``tilelang-e2e``: this work (fused producer, fused GEMM);
* ``cutlass-gemm``: CUTLASS 4.6.1 SM100 block-scaled NVFP4 GEMM (best of 4 tile/cluster variants),
  main GEMM only, no LoRA / wcscales / bias -- a lower bound for any unfused design;
* ``cutlass-svdq``: the SVDQ contract with CUTLASS: cuBLAS BF16 LoRA-up GEMM + CUTLASS NVFP4 GEMM
  with an EVT epilogue (per-column wcscales, per-column bias, + C);
* ``cublaslt-gemm``: ``torch._scaled_mm`` NVFP4 (cuBLASLt), main GEMM only;
* ``bf16-linear``: dense cuBLAS BF16 ``F.linear`` (the unquantized layer).

INT4 rows: ``tilelang-*`` vs the project's native INT4 kernels (``native-quant`` / ``native-gemm`` /
``native-e2e``, nunchaku-style ``mma.sync s4``; the only INT4 implementation that runs on sm_110).

Timing: CUDA-graph replays, interleaved round-robin across implementations, median of trials.
The script waits for the GPU to be idle (Thor shares LPDDR5X between CPU and GPU, other GPU
processes halve the bandwidth) and flags contended measurements.

Usage::

  PYTHONPATH=src python bench/kernels/tilelang/bench_svdq_tilelang_thor.py \\
      --shape 4096x3072x3072 --shape 1024x3072x3072 --rank 32 --precision nvfp4 --precision int4 \\
      --json .tmp/svdq_tilelang_thor.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _bench_util import bench_interleaved, other_gpu_processes  # noqa: E402

DEFAULT_SHAPES = (
  "1024x3072x3072",
  "4096x3072x3072",
  "4096x12288x3072",
  "4096x3072x12288",
  "8192x3072x3072",
  "4096x6144x3072",
  "8192x6144x3072",
)


def _wait_idle(timeout_s: float) -> list[int]:
  t0 = time.time()
  busy = other_gpu_processes()
  while busy and time.time() - t0 < timeout_s:
    time.sleep(5)
    busy = other_gpu_processes()
  return busy


def _make_layer(m: int, n: int, k: int, rank: int, precision: str, dev: str):
  from cache_dit.quantization.svdquant import SVDQW4A4Linear, quantize_linear_svdq_w4a4

  torch.manual_seed(1234)
  lin = nn.Linear(k, n, bias=True).to(dev, torch.bfloat16)
  calib = torch.randn(256, k, device=dev, dtype=torch.bfloat16)
  sd = quantize_linear_svdq_w4a4(lin,
                                 calib,
                                 rank=rank,
                                 precision=precision,
                                 torch_dtype=torch.bfloat16,
                                 device=dev,
                                 return_state_dict=True)
  layers = {}
  for runtime in ("tilelang", "native"):
    mod = SVDQW4A4Linear(k,
                         n,
                         rank=rank,
                         bias=True,
                         precision=precision,
                         runtime_kernel=runtime,
                         torch_dtype=torch.bfloat16,
                         device=dev)
    mod.load_state_dict(sd)
    layers[runtime] = mod
  return lin, layers


def _fp32_reference_nvfp4(x, layer):
  from cache_dit.kernels._tilelang import _layouts as L
  from cache_dit.kernels._tilelang import _reference as ref
  from cache_dit.quantization.svdquant.packing import convert_svdq_nvfp4_pack_to_cute

  n, k = layer.out_features, layer.in_features
  q, ws, up, down, b, wcs, sm = convert_svdq_nvfp4_pack_to_cute(layer.qweight, layer.wscales,
                                                                layer.proj_up, layer.proj_down,
                                                                layer.bias, layer.wcscales,
                                                                layer.smooth_factor)
  w_deq = ref.dequant_nvfp4(L.unpack_nibbles(q), L.unpack_sf_atoms(ws, n, k // 16))
  ac, asf = ref.quantize_nvfp4_ref(x, sm)
  return ref.svdq_gemm_ref(ref.dequant_nvfp4(ac, asf), w_deq, ref.lora_down_ref(x, down), up, b,
                           wcs, 1.0)


def _fp32_reference_int4(x, layer, pack):
  from cache_dit.kernels._tilelang import _layouts as L
  from cache_dit.kernels._tilelang import _reference as ref

  k = layer.in_features
  codes = (L.unpack_nibbles(pack.qweight).to(torch.int32) ^ 8) - 8
  ac, asc = ref.quantize_int4_ref(x, L._unpack_native_vector(layer.smooth_factor, k))
  return ref.svdq_gemm_ref(ref.dequant_int4(ac.float(), asc),
                           ref.dequant_int4(codes.float(), pack.wscales.T),
                           ref.lora_down_ref(x, L._unpack_native_lowrank(layer.proj_down, True)),
                           L._unpack_native_lowrank(layer.proj_up, False),
                           L._unpack_native_vector(layer.bias, layer.out_features))


def bench_shape(m, n, k, rank, precision, args) -> dict:
  from cache_dit.kernels._tilelang import _reference as ref
  from cache_dit.kernels._tilelang import svdq as tl

  dev = "cuda"
  lin, layers = _make_layer(m, n, k, rank, precision, dev)
  tlm, nat = layers["tilelang"], layers["native"]
  pack = tlm._get_tilelang_pack()
  x = torch.randn(m, k, device=dev, dtype=torch.bfloat16)
  flops = 2.0 * m * n * k
  res = {"shape": f"{m}x{n}x{k}", "rank": rank, "precision": precision, "rows": {}, "accuracy": {}}

  with torch.no_grad():
    qa, asc, la = tl.svdq_quantize_w4a4_tilelang(x, pack)
    y_tl = tl.svdq_gemm_w4a4_tilelang(qa, asc, la, pack)
    y_bf = lin(x)
  fns = {
    "tilelang-quant": lambda: tl.svdq_quantize_w4a4_tilelang(x, pack),
    "tilelang-gemm": lambda: tl.svdq_gemm_w4a4_tilelang(qa, asc, la, pack),
    "tilelang-e2e": lambda: tl.svdq_linear_w4a4_tilelang(x, pack),
    "bf16-linear": lambda: F.linear(x, lin.weight, lin.bias),
  }
  names = {}
  if precision == "nvfp4":
    y_ref = _fp32_reference_nvfp4(x, nat)
    a4 = qa.view(torch.float4_e2m1fn_x2)
    w4 = pack.qweight.view(torch.float4_e2m1fn_x2)
    sa, sb = asc.view(torch.float8_e4m3fn), pack.wscales.view(torch.float8_e4m3fn)
    fns["cublaslt-gemm"] = lambda: torch._scaled_mm(a4, w4.t(), sa, sb, out_dtype=torch.bfloat16)
    if not args.skip_cutlass:
      import cutlass_baseline as cb

      out_c = torch.empty(m, n, dtype=torch.bfloat16, device=dev)
      lora_out = torch.empty(m, n, dtype=torch.bfloat16, device=dev)
      la_r = la[:, :rank]
      from cache_dit.quantization.svdquant.packing import convert_svdq_nvfp4_pack_to_cute

      _, _, up, _, b, wcs, _ = convert_svdq_nvfp4_pack_to_cute(nat.qweight, nat.wscales,
                                                               nat.proj_up, nat.proj_down,
                                                               nat.bias, nat.wcscales,
                                                               nat.smooth_factor)
      wcs32 = wcs.float().contiguous()
      # pick the best CUTLASS variant for each epilogue
      plain = {
        v: (lambda v=v: cb.cutlass_nvfp4_gemm(qa, asc, pack.qweight, pack.wscales, out_c, v))
        for v in range(cb.num_variants())
      }
      svdq_v = {
        v: (lambda v=v: cb.svdq_cutlass_gemm(qa, asc, pack.qweight, pack.wscales, la_r, up, wcs32, b,
                                             out_c, lora_out, v))
        for v in range(cb.num_variants())
      }
      t_plain = bench_interleaved({str(v): f for v, f in plain.items()}, iters=10, trials=3)
      t_svdq = bench_interleaved({str(v): f for v, f in svdq_v.items()}, iters=10, trials=3)
      vp = int(min(t_plain, key=t_plain.get))
      vs = int(min(t_svdq, key=t_svdq.get))
      names["cutlass-gemm"] = cb.variant_name(vp)
      names["cutlass-svdq"] = cb.variant_name(vs)
      fns["cutlass-gemm"] = plain[vp]
      fns["cutlass-svdq"] = svdq_v[vs]
      fns["cutlass-svdq-e2e"] = lambda: (tl.svdq_quantize_w4a4_tilelang(x, pack), svdq_v[vs]())
      with torch.no_grad():
        svdq_v[vs]()
        torch.cuda.synchronize()
        res["accuracy"]["cutlass-svdq_vs_fp32ref"] = ref.error_metrics(out_c, y_ref)
        res["accuracy"]["tilelang_vs_cutlass-svdq"] = ref.error_metrics(y_tl, out_c)
  else:
    y_ref = _fp32_reference_int4(x, nat, pack)
    with torch.no_grad():
      nq = nat.quantize(x)
      y_nat = nat.forward_quant(*nq)[:m]
    iters_nat = 1 if flops > 1e11 else 3
    fns_nat = {
      "native-quant": lambda: nat.quantize(x),
      "native-gemm": lambda: nat.forward_quant(*nq),
      "native-e2e": lambda: nat(x),
    }
    t_nat = bench_interleaved(fns_nat, iters=iters_nat, trials=3)
    res["rows"].update({k_: {"us": v} for k_, v in t_nat.items()})
    res["accuracy"]["native_vs_fp32ref"] = ref.error_metrics(y_nat, y_ref)
    res["accuracy"]["native_vs_bf16"] = ref.error_metrics(y_nat, y_bf)
    res["accuracy"]["tilelang_vs_native"] = ref.error_metrics(y_tl, y_nat)
  res["accuracy"]["tilelang_vs_fp32ref"] = ref.error_metrics(y_tl, y_ref)
  res["accuracy"]["tilelang_vs_bf16"] = ref.error_metrics(y_tl, y_bf)

  busy = _wait_idle(args.wait_idle)
  t = bench_interleaved(fns, iters=args.iters, trials=args.trials)
  busy = busy or other_gpu_processes()
  for k_, v in t.items():
    res["rows"][k_] = {"us": v}
  for k_, row in res["rows"].items():
    if "gemm" in k_ or "e2e" in k_ or k_ == "bf16-linear" or k_ == "cutlass-svdq":
      row["tflops"] = flops / row["us"] / 1e6
    if k_ in names:
      row["variant"] = names[k_]
  res["contended"] = bool(busy)
  return res


def _fmt_table(results: list[dict]) -> str:
  lines = []
  for r in results:
    lines.append(f"\n### {r['precision'].upper()} {r['shape']} rank={r['rank']}"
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
  parser.add_argument("--precision", action="append", choices=("nvfp4", "int4"), default=None)
  parser.add_argument("--iters", type=int, default=10)
  parser.add_argument("--trials", type=int, default=7)
  parser.add_argument("--wait-idle", type=float, default=600.0, help="seconds to wait for idle GPU")
  parser.add_argument("--skip-cutlass", action="store_true")
  parser.add_argument("--json", type=str, default=None)
  args = parser.parse_args()
  torch.set_grad_enabled(False)
  shapes = args.shape or list(DEFAULT_SHAPES)
  ranks = args.rank or [32]
  precisions = args.precision or ["nvfp4", "int4"]
  results = []
  for precision in precisions:
    for shape in shapes:
      m, n, k = (int(v) for v in shape.lower().split("x"))
      for rank in ranks:
        r = bench_shape(m, n, k, rank, precision, args)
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
