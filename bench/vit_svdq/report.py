"""Aggregate bench/vit_svdq/results/*.json into a markdown report."""
import glob
import json
import os
import sys

import numpy as np
import torch

R = sys.argv[1] if len(sys.argv) > 1 else "bench/vit_svdq/results"
ORDER = ["fp32", "bf16", "nvfp4_online", "svdq_nvfp4_r32_dq", "svdq_nvfp4_r64_dq", "svdq_nvfp4_r128_dq",
         "svdq_nvfp4_r32_ptq", "svdq_nvfp4_r64_ptq", "svdq_nvfp4_r128_ptq",
         "svdq_nvfp4_r32_dq_hiprec", "svdq_nvfp4_r64_dq_hiprec", "svdq_nvfp4_r128_dq_hiprec"]
res = {n: json.load(open(f"{R}/{n}.json")) for n in ORDER if os.path.exists(f"{R}/{n}.json")}
lg = {n: torch.from_numpy(np.load(f"{R}/{n}_logits.npy")).float() for n in res}


def fidelity(q, ref):
  lq, lr = lg[q], lg[ref]
  cos = torch.nn.functional.cosine_similarity(lq, lr, dim=1).mean().item()
  mse = (lq - lr).pow(2).mean().item()
  agree = (lq.argmax(1) == lr.argmax(1)).float().mean().item() * 100
  kl = torch.nn.functional.kl_div(lq.log_softmax(1), lr.log_softmax(1), log_target=True,
                                  reduction="batchmean").item()
  return cos, mse, agree, kl


any_ = next(iter(res.values()))
L = []
L.append(f"# ViT-B/16 + SVDQuant on ImageNet-val\n")
L.append(f"- Model: `{any_['model']}` (timm); GPU: {any_['gpu']}; runtime: TileLang NVFP4 (`runtime_kernel=tilelang`)")
L.append(f"- Eval set: {any_['n_eval']} ImageNet-val images (held out from the {any_['n_calib']} images used for PTQ calibration), batch {any_['bs']}")
L.append("- Quantized layers: every `nn.Linear` inside the 12 transformer `Block`s (qkv, proj, fc1, fc2 = 48 layers). patch_embed (Conv2d), head, LayerNorm, attention softmax stay bf16.\n")

L.append("## Accuracy\n")
L.append("| config | top-1 | top-5 | Δtop-1 vs bf16 | Δtop-1 vs fp32 |")
L.append("|---|---:|---:|---:|---:|")
for n, r in res.items():
  d16 = r["top1"] - res["bf16"]["top1"] if "bf16" in res else float("nan")
  d32 = r["top1"] - res["fp32"]["top1"] if "fp32" in res else float("nan")
  L.append(f"| {n} | {r['top1']:.2f} | {r['top5']:.2f} | {d16:+.2f} | {d32:+.2f} |")

L.append("\n## Output fidelity vs bf16 logits\n")
L.append("| config | logit cosine | logit MSE | top-1 agreement (%) | KL(bf16 ‖ q) |")
L.append("|---|---:|---:|---:|---:|")
for n in res:
  if n in ("bf16", ) or "bf16" not in res:
    continue
  c, m, ag, kl = fidelity(n, "bf16")
  L.append(f"| {n} | {c:.5f} | {m:.4f} | {ag:.2f} | {kl:.4f} |")

bss = list(any_["latency"].keys())


def lat_table(key, title):
  L.append(f"\n## {title}\n")
  L.append("| config | " + " | ".join(f"bs={b}" for b in bss) + " | speedup vs bf16 | weights (MB) |")
  L.append("|---|" + "---:|" * len(bss) + "---|---:|")
  for n, r in res.items():
    lat = " | ".join(f"{r[key][b]['median_ms']:.2f}" for b in bss)
    sp = ", ".join(f"{res['bf16'][key][b]['median_ms'] / r[key][b]['median_ms']:.2f}x" for b in bss) if "bf16" in res else "-"
    L.append(f"| {n} | {lat} | {sp} | {r['weight_MB']:.0f} |")


lat_table("latency", "Latency, eager (median ms / forward, CUDA events)")
lat_table("latency_graph", "Latency, CUDA Graph replay (median ms / forward)")
if any("latency_compile_graph" in r for r in res.values()):
  res_c = {n: r for n, r in res.items() if "latency_compile_graph" in r}
  _res, res = res, res_c
  lat_table("latency_compile_graph", "Latency, torch.compile + CUDA Graph replay (median ms / forward)")
  res = _res
L.append("\n## Throughput, CUDA Graph (img/s)\n")
L.append("| config | " + " | ".join(f"bs={b}" for b in bss) + " |")
L.append("|---|" + "---:|" * len(bss))
for n, r in res.items():
  L.append(f"| {n} | " + " | ".join(f"{r['latency_graph'][b]['img_per_s']:.0f}" for b in bss) + " |")

L.append("\n## Quantization cost\n")
L.append("| config | quantize time (s) | quantized modules |")
L.append("|---|---:|---:|")
for n, r in res.items():
  if r["quantize_seconds"]:
    L.append(f"| {n} | {r['quantize_seconds']:.1f} | {r.get('n_quantized_modules', '-')} |")
out = "\n".join(L) + "\n"
open(f"{R}/report.md", "w").write(out)
print(out)
