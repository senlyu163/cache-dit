## 环境

- 设备：NVIDIA Thor（20 SM），GPU 时钟 1575 MHz，EMC 4266 MHz
- 软件：torch 2.14.0a0+4fdf77b940.nv26.08（CUDA 13.4），timm 1.0.31，tilelang 0.1.15+cu134.git438e2db0，cache-dit be1dc58e（工作区改动：M src/cache_dit/kernels/_tilelang/_ptx.py， M src/cache_dit/kernels/_tilelang/autotune.py）
- 模型：`vit_base_patch16_224.augreg2_in21k_ft_in1k`；评测 49000 张，PTQ 校准 1000 张（与评测集不重叠），batch size 1

## 精度（ImageNet-val，49000 张，batch 1）

| 配置 | top-1 (%) | top-5 (%) | Δtop-1 vs FP32（95% CI） | Δtop-5 vs FP32 |
|---|---:|---:|---:|---:|
| FP32（原始精度，IEEE） | 85.07 | 97.53 | — | — |
| FP32 权重 + TF32 计算 | 85.07 | 97.53 | +0.00（±0.01） | +0.00 |
| BF16（未量化） | 85.06 | 97.53 | -0.02（±0.04） | +0.00 |
| SVDQuant NVFP4 r32 PTQ | 84.60 | 97.37 | -0.47（±0.14） | -0.17 |
| SVDQuant NVFP4 r64 PTQ | 84.72 | 97.41 | -0.33（±0.14） | -0.12 |
| SVDQuant NVFP4 r128 PTQ | 84.77 | 97.44 | -0.33（±0.12） | -0.09 |
| SVDQuant NVFP4 r32 DQ（无校准） | 84.47 | 97.39 | -0.60（±0.14） | -0.14 |

## 与 FP32 模型输出的一致性（逐张图片的 logits，取平均）

| 配置 | top-1 预测一致率 (%) | top-5 重合率 (%) | logits 余弦相似度 | logits 相对 L2 误差 | KL(FP32 ‖ 配置) |
|---|---:|---:|---:|---:|---:|
| FP32 权重 + TF32 计算 | 99.99 | 99.94 | 1.0000 | 0.0010 | 0.0000 |
| BF16（未量化） | 99.71 | 98.89 | 0.9998 | 0.0201 | 0.0001 |
| SVDQuant NVFP4 r32 PTQ | 96.27 | 87.35 | 0.9604 | 0.2866 | 0.0236 |
| SVDQuant NVFP4 r64 PTQ | 96.61 | 88.04 | 0.9642 | 0.2697 | 0.0197 |
| SVDQuant NVFP4 r128 PTQ | 97.23 | 89.64 | 0.9733 | 0.2300 | 0.0138 |
| SVDQuant NVFP4 r32 DQ（无校准） | 96.19 | 87.10 | 0.9607 | 0.2851 | 0.0248 |

## 单张图片推理延迟（batch 1，中位数 ms，CUDA event 计时，1000 次）

| 配置 | eager | CUDA Graph | torch.compile + CUDA Graph | 相对 BF16（CUDA Graph） | 相对 FP32（CUDA Graph） | 每次前向读取的权重 (MB) |
|---|---:|---:|---:|---:|---:|---:|
| FP32（原始精度，IEEE） | 11.864 | 11.528 | 11.400 | 0.13x | 1.00x | 346.3 |
| FP32 权重 + TF32 计算 | 3.999 | 3.478 | 3.180 | 0.44x | 3.32x | 346.3 |
| BF16（未量化） | 2.165 | 1.521 | 1.459 | 1.00x | 7.58x | 173.1 |
| SVDQuant NVFP4 r32 PTQ | 5.726 | 1.622 | 1.527 | 0.94x | 7.11x | 66.4 |
| SVDQuant NVFP4 r64 PTQ | 5.707 | 1.799 | 1.707 | 0.85x | 6.41x | 70.5 |
| SVDQuant NVFP4 r128 PTQ | 5.731 | 2.035 | 1.938 | 0.75x | 5.66x | 89.4 |
| SVDQuant NVFP4 r32 DQ（无校准） | 5.864 | 1.623 | 1.526 | 0.94x | 7.10x | 66.4 |

延迟分布（CUDA Graph，ms）：

| 配置 | p5 | 中位数 | p95 | 5 轮各自的中位数 |
|---|---:|---:|---:|---|
| FP32（原始精度，IEEE） | 11.514 | 11.528 | 11.599 | 11.579, 11.527, 11.527, 11.527, 11.526 |
| FP32 权重 + TF32 计算 | 3.465 | 3.478 | 3.527 | 3.475, 3.479, 3.484, 3.477, 3.477 |
| BF16（未量化） | 1.516 | 1.521 | 1.535 | 1.523, 1.521, 1.521, 1.521, 1.521 |
| SVDQuant NVFP4 r32 PTQ | 1.618 | 1.622 | 1.627 | 1.622, 1.622, 1.622, 1.622, 1.621 |
| SVDQuant NVFP4 r64 PTQ | 1.796 | 1.799 | 1.818 | 1.801, 1.800, 1.798, 1.799, 1.799 |
| SVDQuant NVFP4 r128 PTQ | 2.029 | 2.035 | 2.041 | 2.035, 2.035, 2.036, 2.035, 2.035 |
| SVDQuant NVFP4 r32 DQ（无校准） | 1.619 | 1.623 | 1.629 | 1.624, 1.623, 1.623, 1.624, 1.623 |

## 量化开销（batch 1）

| 配置 | 校准前向（1000 张，batch 1）s | 量化总时间 s | 量化的线性层 | 显存中的参数 (MB) |
|---|---:|---:|---:|---:|
| SVDQuant NVFP4 r32 PTQ | 7.0 | 28.5 | 48 | 139 |
| SVDQuant NVFP4 r64 PTQ | 7.0 | 28.5 | 48 | 152 |
| SVDQuant NVFP4 r128 PTQ | 7.0 | 28.7 | 48 | 190 |
| SVDQuant NVFP4 r32 DQ（无校准） | —（不需要数据） | 21.4 | 48 | 139 |

## 检查项

- FP32（原始精度，IEEE）：CUDA Graph 与 eager 的 logits 最大差 0，torch.compile 与 eager 的 logits 最大差 1.96e-05
- FP32 权重 + TF32 计算：CUDA Graph 与 eager 的 logits 最大差 0，torch.compile 与 eager 的 logits 最大差 0.00608
- BF16（未量化）：CUDA Graph 与 eager 的 logits 最大差 0，torch.compile 与 eager 的 logits 最大差 0.156
- SVDQuant NVFP4 r32 PTQ：CUDA Graph 与 eager 的 logits 最大差 0，torch.compile 与 eager 的 logits 最大差 0.844
  - TileLang 内核配置来源：tuned at M=197
- SVDQuant NVFP4 r64 PTQ：CUDA Graph 与 eager 的 logits 最大差 0，torch.compile 与 eager 的 logits 最大差 1.25
  - TileLang 内核配置来源：tuned at M=197
- SVDQuant NVFP4 r128 PTQ：CUDA Graph 与 eager 的 logits 最大差 0，torch.compile 与 eager 的 logits 最大差 0.844
  - TileLang 内核配置来源：tuned at M=197
- SVDQuant NVFP4 r32 DQ（无校准）：CUDA Graph 与 eager 的 logits 最大差 0，torch.compile 与 eager 的 logits 最大差 0.938
  - TileLang 内核配置来源：tuned at M=197
