"""Tables of the batch-1 ViT-B/16 SVDQuant evaluation (bench/vit_svdq/results_bs1/*.json, *_logits.npy).

Prints markdown tables (accuracy, output fidelity vs the FP32 model, latency, quantization cost) and
writes them to <results>/tables.md. The narrative report (report.md) quotes these tables.
"""
import json
import math
import os
import sys

import numpy as np
import torch

R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "results_bs1")
ORDER = ["fp32", "fp32_tf32", "bf16", "svdq_r32", "svdq_r64", "svdq_r128", "svdq_r32_dq"]
LABEL = {
  "fp32": "FP32（原始精度，IEEE）",
  "fp32_tf32": "FP32 权重 + TF32 计算",
  "bf16": "BF16（未量化）",
  "svdq_r32": "SVDQuant NVFP4 r32 PTQ",
  "svdq_r64": "SVDQuant NVFP4 r64 PTQ",
  "svdq_r128": "SVDQuant NVFP4 r128 PTQ",
  "svdq_r32_dq": "SVDQuant NVFP4 r32 DQ（无校准）",
}
MB = 2**20 / 1e6  # the JSON files store MiB; the tables use MB = 1e6 bytes
res = {n: json.load(open(f"{R}/{n}.json")) for n in ORDER if os.path.exists(f"{R}/{n}.json")}
lg = {n: torch.from_numpy(np.load(f"{R}/{n}_logits.npy")).float() for n in res}
idx = np.load(f"{R}/eval_idx.npy")
y = torch.from_numpy(np.load("/root/data/imagenet_val/val224_timm_y.npy").astype(np.int64)[idx])
REF = "fp32"


def paired_delta(q, ref):
  """top-1 difference q - ref in points and its 95% CI (paired, normal approximation)."""

  cq, cr = (lg[q].argmax(1) == y).float(), (lg[ref].argmax(1) == y).float()
  d = cq - cr
  n = len(d)
  return d.mean().item() * 100, 1.96 * d.std(unbiased=True).item() / math.sqrt(n) * 100


def fidelity(q, ref):
  lq, lr = lg[q], lg[ref]
  cos = torch.nn.functional.cosine_similarity(lq, lr, dim=1)
  rel = (lq - lr).norm(dim=1) / lr.norm(dim=1)
  agree = (lq.argmax(1) == lr.argmax(1)).float().mean().item() * 100
  t5q, t5r = lq.topk(5, 1).indices, lr.topk(5, 1).indices
  overlap = (t5q[:, :, None] == t5r[:, None, :]).any(2).float().sum(1).mean().item() / 5 * 100
  kl = torch.nn.functional.kl_div(lq.log_softmax(1), lr.log_softmax(1), log_target=True,
                                  reduction="batchmean").item()
  return cos.mean().item(), rel.mean().item(), agree, overlap, kl


L = []
any_ = res[REF] if REF in res else next(iter(res.values()))
e = any_["env"]
L.append("## 环境\n")
L.append(f"- 设备：{e['gpu']}（{e['sms']} SM），GPU 时钟 {int(e['gpu_clock_hz']) / 1e6:.0f} MHz，"
         f"EMC {int(e['emc_clock_hz']) / 1e6:.0f} MHz")
L.append(f"- 软件：torch {e['torch']}（CUDA {e['cuda']}），timm {e['timm']}，tilelang {e['tilelang']}，"
         f"cache-dit {e['git_commit']}（工作区改动：{e['git_dirty'] or '无'}）".replace("\n", "，"))
L.append(f"- 模型：`{any_['model']}`；评测 {any_['n_eval']} 张，PTQ 校准 {any_['n_calib']} 张（与评测集不重叠），"
         "batch size 1\n")

L.append("## 精度（ImageNet-val，49000 张，batch 1）\n")
L.append("| 配置 | top-1 (%) | top-5 (%) | Δtop-1 vs FP32（95% CI） | Δtop-5 vs FP32 |")
L.append("|---|---:|---:|---:|---:|")
for n, r in res.items():
  if n == REF:
    L.append(f"| {LABEL[n]} | {r['top1']:.2f} | {r['top5']:.2f} | — | — |")
    continue
  d, ci = paired_delta(n, REF)
  L.append(f"| {LABEL[n]} | {r['top1']:.2f} | {r['top5']:.2f} | {d:+.2f}（±{ci:.2f}） | "
           f"{r['top5'] - res[REF]['top5']:+.2f} |")

L.append("\n## 与 FP32 模型输出的一致性（逐张图片的 logits，取平均）\n")
L.append("| 配置 | top-1 预测一致率 (%) | top-5 重合率 (%) | logits 余弦相似度 | logits 相对 L2 误差 | KL(FP32 ‖ 配置) |")
L.append("|---|---:|---:|---:|---:|---:|")
for n in res:
  if n == REF:
    continue
  c, rel, ag, ov, kl = fidelity(n, REF)
  L.append(f"| {LABEL[n]} | {ag:.2f} | {ov:.2f} | {c:.4f} | {rel:.4f} | {kl:.4f} |")


def lat(n, mode):
  return res[n]["latency"].get(mode, {}).get("median_ms")


L.append("\n## 单张图片推理延迟（batch 1，中位数 ms，CUDA event 计时，1000 次）\n")
L.append("| 配置 | eager | CUDA Graph | torch.compile + CUDA Graph | 相对 BF16（CUDA Graph） | "
         "相对 FP32（CUDA Graph） | 每次前向读取的权重 (MB) |")
L.append("|---|---:|---:|---:|---:|---:|---:|")
for n, r in res.items():
  cells = [f"{lat(n, m):.3f}" if lat(n, m) else "—" for m in ("eager", "graph", "compile_graph")]
  g = lat(n, "graph")
  sp16 = f"{lat('bf16', 'graph') / g:.2f}x" if "bf16" in res else "—"
  sp32 = f"{lat('fp32', 'graph') / g:.2f}x" if "fp32" in res else "—"
  L.append(f"| {LABEL[n]} | " + " | ".join(cells) + f" | {sp16} | {sp32} | "
           f"{r['deployed_weight_MB'] * MB:.1f} |")

L.append("\n延迟分布（CUDA Graph，ms）：\n")
L.append("| 配置 | p5 | 中位数 | p95 | 5 轮各自的中位数 |")
L.append("|---|---:|---:|---:|---|")
for n, r in res.items():
  t = r["latency"]["graph"]
  L.append(f"| {LABEL[n]} | {t['p5_ms']:.3f} | {t['median_ms']:.3f} | {t['p95_ms']:.3f} | "
           + ", ".join(f"{v:.3f}" for v in t["round_medians_ms"]) + " |")

L.append("\n## 量化开销（batch 1）\n")
L.append("| 配置 | 校准前向（1000 张，batch 1）s | 量化总时间 s | 量化的线性层 | 显存中的参数 (MB) |")
L.append("|---|---:|---:|---:|---:|")
for n, r in res.items():
  if r.get("quant_type"):
    cal = f"{r['calibrate_seconds']:.1f}" if r["calibrate_seconds"] else "—（不需要数据）"
    L.append(f"| {LABEL[n]} | {cal} | {r['quantize_seconds']:.1f} | {r['n_quantized_linears']} | "
             f"{r['resident_alloc_MB'] * MB:.0f} |")

L.append("\n## 检查项\n")
for n, r in res.items():
  extra = ""
  if "compile_vs_eager_max_abs" in r:
    extra = f"，torch.compile 与 eager 的 logits 最大差 {r['compile_vs_eager_max_abs']:.3g}"
  L.append(f"- {LABEL[n]}：CUDA Graph 与 eager 的 logits 最大差 {r['graph_vs_eager_max_abs']:.3g}{extra}")
  if r.get("kernel_configs"):
    src = sorted({v for c in r["kernel_configs"].values() for v in c.values()})
    L.append(f"  - TileLang 内核配置来源：{', '.join(src)}")
out = "\n".join(L) + "\n"
open(f"{R}/tables.md", "w").write(out)
print(out)
