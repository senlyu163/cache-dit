# ViT-B/16 + SVDQuant on ImageNet-val

- Model: `vit_base_patch16_224.augreg2_in21k_ft_in1k` (timm); GPU: NVIDIA Thor; runtime: TileLang NVFP4 (`runtime_kernel=tilelang`)
- Eval set: 49000 ImageNet-val images (held out from the 1000 images used for PTQ calibration), batch 100
- Quantized layers: every `nn.Linear` inside the 12 transformer `Block`s (qkv, proj, fc1, fc2 = 48 layers). patch_embed (Conv2d), head, LayerNorm, attention softmax stay bf16.

## Accuracy

| config | top-1 | top-5 | Δtop-1 vs bf16 | Δtop-1 vs fp32 |
|---|---:|---:|---:|---:|
| fp32 | 85.17 | 97.55 | +0.04 | +0.00 |
| bf16 | 85.13 | 97.55 | +0.00 | -0.04 |
| svdq_nvfp4_r32_dq | 82.83 | 96.43 | -2.30 | -2.34 |
| svdq_nvfp4_r64_dq | 79.31 | 94.54 | -5.82 | -5.85 |
| svdq_nvfp4_r128_dq | 84.80 | 97.42 | -0.33 | -0.36 |
| svdq_nvfp4_r32_ptq | 81.85 | 95.99 | -3.28 | -3.32 |
| svdq_nvfp4_r64_ptq | 81.32 | 95.65 | -3.80 | -3.84 |
| svdq_nvfp4_r128_ptq | 84.80 | 97.44 | -0.33 | -0.37 |
| svdq_nvfp4_r32_dq_hiprec | 82.34 | 96.23 | -2.79 | -2.83 |
| svdq_nvfp4_r64_dq_hiprec | 82.42 | 96.36 | -2.71 | -2.74 |
| svdq_nvfp4_r128_dq_hiprec | 84.82 | 97.42 | -0.31 | -0.35 |

## Output fidelity vs bf16 logits

| config | logit cosine | logit MSE | top-1 agreement (%) | KL(bf16 ‖ q) |
|---|---:|---:|---:|---:|
| fp32 | 0.99977 | 0.0002 | 99.75 | 0.0001 |
| svdq_nvfp4_r32_dq | 0.84955 | 0.2157 | 92.62 | 0.1190 |
| svdq_nvfp4_r64_dq | 0.75889 | 0.3882 | 87.79 | 0.2835 |
| svdq_nvfp4_r128_dq | 0.97320 | 0.0305 | 96.97 | 0.0157 |
| svdq_nvfp4_r32_ptq | 0.80110 | 0.2962 | 90.95 | 0.1631 |
| svdq_nvfp4_r64_ptq | 0.80280 | 0.2993 | 90.65 | 0.1853 |
| svdq_nvfp4_r128_ptq | 0.97284 | 0.0301 | 97.16 | 0.0153 |
| svdq_nvfp4_r32_dq_hiprec | 0.82718 | 0.2412 | 91.57 | 0.1390 |
| svdq_nvfp4_r64_dq_hiprec | 0.82731 | 0.2455 | 91.93 | 0.1332 |
| svdq_nvfp4_r128_dq_hiprec | 0.97294 | 0.0313 | 97.00 | 0.0164 |

## Latency, eager (median ms / forward, CUDA events)

| config | bs=1 | bs=8 | bs=32 | bs=100 | speedup vs bf16 | weights (MB) |
|---|---:|---:|---:|---:|---|---:|
| fp32 | 4.09 | 13.52 | 62.56 | 249.57 | 0.49x, 0.43x, 0.39x, 0.42x | 330 |
| bf16 | 2.00 | 5.76 | 24.59 | 103.89 | 1.00x, 1.00x, 1.00x, 1.00x | 165 |
| svdq_nvfp4_r32_dq | 5.84 | 6.48 | 26.55 | 89.68 | 0.34x, 0.89x, 0.93x, 1.16x | 58 |
| svdq_nvfp4_r64_dq | 5.91 | 6.86 | 27.17 | 91.20 | 0.34x, 0.84x, 0.90x, 1.14x | 67 |
| svdq_nvfp4_r128_dq | 5.78 | 8.31 | 29.27 | 93.14 | 0.35x, 0.69x, 0.84x, 1.12x | 85 |
| svdq_nvfp4_r32_ptq | 5.80 | 6.10 | 26.33 | 89.71 | 0.35x, 0.94x, 0.93x, 1.16x | 58 |
| svdq_nvfp4_r64_ptq | 5.86 | 6.69 | 27.56 | 90.94 | 0.34x, 0.86x, 0.89x, 1.14x | 67 |
| svdq_nvfp4_r128_ptq | 5.77 | 8.64 | 29.25 | 92.65 | 0.35x, 0.67x, 0.84x, 1.12x | 85 |
| svdq_nvfp4_r32_dq_hiprec | 5.69 | 6.07 | 26.71 | 90.06 | 0.35x, 0.95x, 0.92x, 1.15x | 58 |
| svdq_nvfp4_r64_dq_hiprec | 5.84 | 6.70 | 27.42 | 91.57 | 0.34x, 0.86x, 0.90x, 1.13x | 67 |
| svdq_nvfp4_r128_dq_hiprec | 5.91 | 8.38 | 29.28 | 93.15 | 0.34x, 0.69x, 0.84x, 1.12x | 85 |

## Latency, CUDA Graph replay (median ms / forward)

| config | bs=1 | bs=8 | bs=32 | bs=100 | speedup vs bf16 | weights (MB) |
|---|---:|---:|---:|---:|---|---:|
| fp32 | 3.91 | 13.00 | 61.25 | 249.39 | 0.39x, 0.42x, 0.40x, 0.41x | 330 |
| bf16 | 1.53 | 5.45 | 24.39 | 103.27 | 1.00x, 1.00x, 1.00x, 1.00x | 165 |
| svdq_nvfp4_r32_dq | 1.77 | 5.60 | 24.54 | 88.66 | 0.86x, 0.97x, 0.99x, 1.16x | 58 |
| svdq_nvfp4_r64_dq | 2.53 | 6.25 | 25.83 | 90.01 | 0.60x, 0.87x, 0.94x, 1.15x | 67 |
| svdq_nvfp4_r128_dq | 4.00 | 7.61 | 28.44 | 92.16 | 0.38x, 0.72x, 0.86x, 1.12x | 85 |
| svdq_nvfp4_r32_ptq | 1.77 | 5.55 | 25.10 | 88.68 | 0.86x, 0.98x, 0.97x, 1.16x | 58 |
| svdq_nvfp4_r64_ptq | 2.53 | 5.94 | 25.84 | 90.35 | 0.60x, 0.92x, 0.94x, 1.14x | 67 |
| svdq_nvfp4_r128_ptq | 4.00 | 7.82 | 27.57 | 91.80 | 0.38x, 0.70x, 0.88x, 1.12x | 85 |
| svdq_nvfp4_r32_dq_hiprec | 1.77 | 5.59 | 25.23 | 89.06 | 0.86x, 0.97x, 0.97x, 1.16x | 58 |
| svdq_nvfp4_r64_dq_hiprec | 2.52 | 6.18 | 26.13 | 90.65 | 0.61x, 0.88x, 0.93x, 1.14x | 67 |
| svdq_nvfp4_r128_dq_hiprec | 4.01 | 7.59 | 27.88 | 92.58 | 0.38x, 0.72x, 0.87x, 1.12x | 85 |

## Throughput, CUDA Graph (img/s)

| config | bs=1 | bs=8 | bs=32 | bs=100 |
|---|---:|---:|---:|---:|
| fp32 | 256 | 615 | 522 | 401 |
| bf16 | 655 | 1468 | 1312 | 968 |
| svdq_nvfp4_r32_dq | 565 | 1428 | 1304 | 1128 |
| svdq_nvfp4_r64_dq | 395 | 1280 | 1239 | 1111 |
| svdq_nvfp4_r128_dq | 250 | 1051 | 1125 | 1085 |
| svdq_nvfp4_r32_ptq | 565 | 1441 | 1275 | 1128 |
| svdq_nvfp4_r64_ptq | 395 | 1347 | 1238 | 1107 |
| svdq_nvfp4_r128_ptq | 250 | 1023 | 1161 | 1089 |
| svdq_nvfp4_r32_dq_hiprec | 565 | 1431 | 1268 | 1123 |
| svdq_nvfp4_r64_dq_hiprec | 396 | 1295 | 1225 | 1103 |
| svdq_nvfp4_r128_dq_hiprec | 249 | 1055 | 1148 | 1080 |

## Quantization cost

| config | quantize time (s) | quantized modules |
|---|---:|---:|
| svdq_nvfp4_r32_dq | 2.1 | 48 |
| svdq_nvfp4_r64_dq | 2.2 | 48 |
| svdq_nvfp4_r128_dq | 2.6 | 48 |
| svdq_nvfp4_r32_ptq | 3.9 | 48 |
| svdq_nvfp4_r64_ptq | 4.1 | 48 |
| svdq_nvfp4_r128_ptq | 4.5 | 48 |
| svdq_nvfp4_r32_dq_hiprec | 22.2 | 48 |
| svdq_nvfp4_r64_dq_hiprec | 22.3 | 48 |
| svdq_nvfp4_r128_dq_hiprec | 22.4 | 48 |
