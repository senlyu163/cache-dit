# ViT-B/16 + SVDQuant（W4A4 NVFP4）在 Jetson Thor 上的 batch 1 评测

## 结论

- **精度**：SVDQuant PTQ（rank 32 / 64 / 128，用 1000 张图片逐张校准）在 49000 张 ImageNet-val 图片上的 top-1 为 84.60 / 84.72 / 84.77%，比 FP32 原模型（85.07%）低 0.47 / 0.33 / 0.33 个点。不用校准数据的 DQ（rank 32）低 0.60 个点。95% 置信区间约 ±0.14 个点，各 SVDQuant 配置之间的差别都在这个范围内。BF16 与 FP32 没有可测的差别（-0.02 ± 0.04）。
- **延迟**（单张图片，CUDA Graph）：FP32 11.53 ms，BF16 1.52 ms，SVDQuant r32 1.62 ms、r64 1.80 ms、r128 2.04 ms。SVDQuant 比 FP32 快 5.7–7.1 倍，但延迟比未量化的 BF16 高 7–34%。eager 模式下 SVDQuant 为 5.73 ms，是 BF16（2.17 ms）的 2.6 倍。
- **SVDQuant 在 Thor 上比 BF16 慢的原因**（详见第 5 节）：
  1. batch 1 只有 197 个 token，线性层受权重读取带宽限制，NVFP4 tensor core 的 4 倍算力用不上，收益只来自权重字节减少。48 个 W4A4 GEMM 共 466 µs，比 BF16 GEMM（927 µs）快 2.0 倍，省下 461 µs。
  2. W4A4 要求每个线性层先把激活量化成 NVFP4，SVDQuant 还要在未量化的激活上算低秩分支的 `x @ proj_down`。这是每层一个额外的内核，48 个共 555 µs（r32），比 GEMM 省下的时间还多。M = 197 时这个内核只用到 20 个 SM 中的 2–12 个，耗时由固定延迟决定，与数据量关系不大。
  3. rank 越大，量化内核越慢（r128 为 902 µs），所以 r64、r128 更慢。
  4. eager 模式下每次调用 SVDQ 线性层的 Python 开销为 88 µs（BF16 `nn.Linear` 为 17 µs），48 层多出约 3.5 ms，GPU 大部分时间在等 CPU。

## 1. 评测设置

| 项目 | 设置 |
|---|---|
| 模型 | timm `vit_base_patch16_224`（默认权重 `augreg2_in21k_ft_in1k`，86.6M 参数，权重为 FP32） |
| 数据 | ImageNet-1k val 50000 张，用 timm 自带的 eval transform 预处理（bicubic Resize 248，CenterCrop 224，mean = std = 0.5）。按固定种子随机抽 1000 张作为 PTQ 校准集，其余 49000 张作为评测集，所有配置都在这 49000 张上评测 |
| 预处理核对 | FP32 在全部 50000 张上 top-1 85.104%、top-5 97.526%；timm 官方结果为 85.108% / 97.530% |
| 量化范围 | 12 个 Block 中全部 48 个 `nn.Linear`（qkv、proj、fc1、fc2）。patch embedding、LayerNorm、attention、head 保持 BF16 |
| SVDQuant PTQ | `QuantizeConfig(quant_type="svdq_nvfp4_r{32,64,128}", repeated_blocks=["Block"], svdq_kwargs={"runtime_kernel": "tilelang", "calibrate_precision": "high"})`。1000 张校准图片逐张前向，记录每层输入的逐通道最大值；按 SmoothQuant（α = 0.5）把激活的离群通道转移到权重；对平滑后的权重做 FP64 全量 SVD，前 r 个奇异方向作为 BF16 低秩分支，残差量化为 NVFP4 |
| SVDQuant DQ | `svdq_nvfp4_r32_dq`：不用数据，平滑因子为 1，其余相同 |
| 数值格式 | 权重和激活都是 NVFP4（E2M1，每 16 个元素一个 FP8 E4M3 scale；权重另有逐通道 scale），低秩分支为 BF16，FP32 累加 |
| 推理内核 | cache-dit 的 TileLang tcgen05 内核（`runtime_kernel="tilelang"`）。每个线性层两个内核：激活量化内核（平滑、NVFP4 量化、`x @ proj_down`）和融合 GEMM（W4A4 矩阵乘、LoRA-up、逐通道 scale、bias）。内核配置来自为 M = 197 自动调优的表 [tuning/vitb_bs1.json](../tuning/vitb_bs1.json)（rank 64 的条目是本次补调的） |
| 对照 | FP32：IEEE FP32，关闭 TF32，即原始精度。NGC 容器设置了 `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1`，会强制 FP32 GEMM 走 TF32，评测脚本去掉了这个变量。FP32 + TF32：容器的默认行为，作为参考。BF16：未量化的半精度模型 |
| batch | 全部为 1：校准逐张进行，精度评测逐张进行（CUDA Graph 重放，前 64 张与 eager 结果逐位一致），延迟按单张测量 |
| 延迟测量 | 同一张输入，预热 50 次，再测 5 轮 × 200 次。每次前向开始时 GPU 空闲（每次之后同步），用 CUDA event 计时，取 1000 次的中位数。执行方式：eager、CUDA Graph、`torch.compile`（默认模式）+ CUDA Graph |
| 设备与软件 | Jetson Thor，20 SM，GPU 1575 MHz，EMC 4266 MHz（LPDDR5X，实测读带宽 263 GB/s）。torch 2.14（NGC 26.08，CUDA 13.4），timm 1.0.31，TileLang 0.1.15，cache-dit `be1dc58e` 加上工作区中未提交的 `_ptx.py`、`autotune.py` 改动 |

## 2. 精度（ImageNet-val，49000 张，batch 1）

| 配置 | top-1 (%) | top-5 (%) | Δtop-1 vs FP32（95% CI） | Δtop-5 vs FP32 |
|---|---:|---:|---:|---:|
| FP32（原始精度，IEEE） | 85.07 | 97.53 | — | — |
| FP32 权重 + TF32 计算 | 85.07 | 97.53 | +0.00（±0.01） | +0.00 |
| BF16（未量化） | 85.06 | 97.53 | -0.02（±0.04） | +0.00 |
| SVDQuant NVFP4 r32 PTQ | 84.60 | 97.37 | -0.47（±0.14） | -0.17 |
| SVDQuant NVFP4 r64 PTQ | 84.72 | 97.41 | -0.33（±0.14） | -0.12 |
| SVDQuant NVFP4 r128 PTQ | 84.77 | 97.44 | -0.33（±0.12） | -0.09 |
| SVDQuant NVFP4 r32 DQ（无校准） | 84.47 | 97.39 | -0.60（±0.14） | -0.14 |

- Δ 是同一批图片上的成对差值，括号内为 95% 置信区间。
- 所有 SVDQuant 配置的下降都显著（区间不含 0）。SVDQuant 配置之间的差别都不显著：r64、r128 比 r32 高 0.13 个点（±0.15），r32 PTQ 比 r32 DQ 高 0.13 个点（±0.16）。能确定的结论是 SVDQuant W4A4 NVFP4 让这个模型的 top-1 下降约 0.3–0.6 个点。

## 3. 与原始精度（FP32）模型的输出对比

逐张图片比较 logits，取 49000 张的平均：

| 配置 | top-1 预测一致率 (%) | top-5 类别重合率 (%) | logits 余弦相似度 | logits 相对 L2 误差 | KL(FP32 ‖ 配置) |
|---|---:|---:|---:|---:|---:|
| FP32 权重 + TF32 计算 | 99.99 | 99.94 | 1.0000 | 0.0010 | 0.0000 |
| BF16（未量化） | 99.71 | 98.89 | 0.9998 | 0.0201 | 0.0001 |
| SVDQuant NVFP4 r32 PTQ | 96.27 | 87.35 | 0.9604 | 0.2866 | 0.0236 |
| SVDQuant NVFP4 r64 PTQ | 96.61 | 88.04 | 0.9642 | 0.2697 | 0.0197 |
| SVDQuant NVFP4 r128 PTQ | 97.23 | 89.64 | 0.9733 | 0.2300 | 0.0138 |
| SVDQuant NVFP4 r32 DQ（无校准） | 96.19 | 87.10 | 0.9607 | 0.2851 | 0.0248 |

- SVDQuant 改变了 2.8–3.8% 图片的 top-1 预测。以 r32 PTQ 为例：1.52% 的图片从对变错，1.05% 从错变对，净下降 0.47 个点。
- logits 的相对 L2 误差为 23–29%（BF16 为 2%），rank 越大越小。

## 4. 单张图片推理延迟（batch 1，中位数，ms）

| 配置 | eager | CUDA Graph | torch.compile + CUDA Graph | 相对 BF16（CUDA Graph） | 相对 FP32（CUDA Graph） | 每次前向读取的权重 (MB) |
|---|---:|---:|---:|---:|---:|---:|
| FP32（原始精度，IEEE） | 11.864 | 11.528 | 11.400 | 0.13x | 1.00x | 346.3 |
| FP32 权重 + TF32 计算 | 3.999 | 3.478 | 3.180 | 0.44x | 3.32x | 346.3 |
| BF16（未量化） | 2.165 | 1.521 | 1.459 | 1.00x | 7.58x | 173.1 |
| SVDQuant NVFP4 r32 PTQ | 5.726 | 1.622 | 1.527 | 0.94x | 7.11x | 66.4 |
| SVDQuant NVFP4 r64 PTQ | 5.707 | 1.799 | 1.707 | 0.85x | 6.41x | 70.5 |
| SVDQuant NVFP4 r128 PTQ | 5.731 | 2.035 | 1.938 | 0.75x | 5.66x | 89.4 |
| SVDQuant NVFP4 r32 DQ（无校准） | 5.864 | 1.623 | 1.526 | 0.94x | 7.10x | 66.4 |

- 延迟很稳定：CUDA Graph 下 p95 比中位数最多高 1.4%，5 轮各自的中位数相差不到 0.5%（完整分布见 [tables.md](tables.md)）。
- **对 FP32（原始精度）**：SVDQuant 快 5.7–7.1 倍（CUDA Graph）。这个差距主要来自 BF16 tensor core，而不是量化。关闭 TF32 后，cuBLAS 对 FP32 GEMM 选的是 CUDA core 上的 SIMT 内核：nsys 中 FP32 前向的 11.7 ms 里有 10.4 ms 是这些 GEMM 内核（`Kernel2`、`gemv2T_kernel_val`），约 3.2 TFLOPS，而 Thor 的 FP32 CUDA core 峰值约 8.1 TFLOPS（20 SM × 128 个 FP32 单元 × 2 × 1.575 GHz）。未量化的 BF16 已经比 FP32 快 7.6 倍。开 TF32 时 FP32 为 3.48 ms，SVDQuant r32 在 CUDA Graph 下仍快 2.1 倍，但在 eager 下比 TF32 慢（5.73 ms 对 4.00 ms）。
- **对 BF16**：三种执行方式下 SVDQuant 都更慢。r32 / r64 / r128 的速度在 CUDA Graph 下为 BF16 的 0.94 / 0.85 / 0.75 倍，在 torch.compile + CUDA Graph 下为 0.96 / 0.85 / 0.75 倍，在 eager 下为 0.38 倍。
- DQ 与 PTQ 的 rank 32 用的是同一组内核，延迟相同。
- torch.compile 只测了延迟。它融合 LayerNorm、GELU 等算子后舍入顺序不同，SVDQuant 的 logits 与 eager 最多差 0.8–1.3（BF16 为 0.16）。精度表中的数字都来自 eager / CUDA Graph 执行的内核。

## 5. 为什么 SVDQuant 在 Thor 上 batch 1 比 BF16 慢

本节的时间来自 nsys（CUDA Graph 逐节点追踪，100 次前向的中位数）。nsys 让一次前向慢 2–4%，所以这里的时间跨度比第 4 节的延迟略大。

### 5.1 时间分解

每次前向（µs）：

| | BF16 | SVDQ r32 | SVDQ r64 | SVDQ r128 |
|---|---:|---:|---:|---:|
| 每次前向的内核数 | 127 | 175 | 175 | 175 |
| 48 个线性层的 GEMM | 926.6 | 465.6 | 464.4 | 524.8 |
| 48 个激活量化内核 | — | 554.7 | 724.5 | 901.6 |
| head（BF16 GEMM） | 9.1 | 9.0 | 9.0 | 9.0 |
| 其余内核（patch embedding、LayerNorm、attention、GELU、残差） | 624.2 | 619.1 | 628.1 | 620.8 |
| 内核之间的空闲 | 27.1 | 25.0 | 25.8 | 30.0 |
| 一次前向的 GPU 时间跨度 | 1586.7 | 1671.7 | 1848.2 | 2084.9 |
| 不开 profiler 时的 CUDA Graph 延迟 | 1521 | 1622 | 1799 | 2035 |

每个线性层，BF16 对 SVDQuant r32（每次调用的 µs；权重为 GEMM 每次调用读取的字节）：

| 层（M×N×K） | BF16 权重 (MB) | BF16 GEMM | r32 权重 (MB) | r32 量化内核 | r32 W4A4 GEMM | r32 合计 | r32 / BF16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| qkv（197×2304×768） | 3.54 | 21.4 | 1.30 | 10.2 | 9.3 | 19.5 | 0.91 |
| proj（197×768×768） | 1.18 | 7.8 | 0.43 | 10.0 | 5.6 | 15.6 | 2.01 |
| fc1（197×3072×768） | 4.72 | 25.1 | 1.74 | 10.0 | 13.7 | 23.7 | 0.94 |
| fc2（197×768×3072） | 4.72 | 22.9 | 1.43 | 16.0 | 10.0 | 26.0 | 1.14 |
| 12 个 Block 合计 | 170.0 | 926.6 | 58.9 | 554.7 | 465.6 | 1020.3 | 1.10 |

r32 权重包括 4-bit 码、FP8 block scale、BF16 LoRA-up、逐通道 scale 和 bias；LoRA-down（`proj_down`，每层 0.05–0.20 MB）由量化内核读取，不在此列。

从 BF16 换成 SVDQuant r32 后，一次前向的变化是：48 个 GEMM 省下 461 µs，新增的 48 个激活量化内核多花 555 µs，其余内核不变，合计多 94 µs，与实测的 0.10 ms 一致。

### 5.2 原因一：batch 1 的线性层受权重带宽限制，W4A4 只省下了权重字节

batch 1 时每个线性层的输入只有 M = 197 个 token。BF16 线性层的计算量是 2·M·N·K 次浮点运算，权重是 2·N·K 字节，每读 1 字节权重只做 M = 197 次运算。Thor 的 BF16 tensor core（258 TFLOPS）与 DRAM（263 GB/s）之比约为 980 次/字节（两者均为 [SVDQ_TILELANG_THOR.md](../../../docs/developer_guide/SVDQ_TILELANG_THOR.md) 第 2 节的实测值），所以这些 GEMM 受访存限制：48 个线性层共 33.5 GFLOP，在 BF16 峰值下只要 130 µs，读 170 MB 权重却至少要 650 µs，实测为 927 µs。

因此 NVFP4 tensor core 的算力是 BF16 的 4 倍（实测 1031 TFLOPS），但在 batch 1 下没有作用，W4A4 的收益只来自权重变小：r32 的 GEMM 每次前向读 59 MB，是 BF16 的 1/2.9。实测 W4A4 GEMM 比 BF16 GEMM 快 1.4–2.3 倍（合计 2.0 倍），没有达到字节比。W4A4 GEMM 的有效带宽为 78–143 GB/s，cuBLAS BF16 GEMM 为 152–206 GB/s，层越小越低（proj 只读 0.43 MB，用了 5.6 µs）：数据量变小后，内核的固定开销（启动、初始化、流水线填充和排空）占比更大。

### 5.3 原因二（主要原因）：每个线性层多了一个激活量化内核

W4A4 GEMM 只接受 NVFP4 激活，所以每个线性层之前都要量化 BF16 激活：乘平滑因子的倒数，每 16 个元素求最大值和 scale，转成 E2M1 码，并写成 GEMM 需要的分块布局。SVDQuant 的低秩分支还要在未量化的激活上算 `x @ proj_down`。cache-dit 把这些放在一个单独的 TileLang 内核里，48 个线性层就多了 48 个内核（每次前向从 127 个变成 175 个）。BF16 没有对应的步骤。

r32 的量化内核在 K = 768 的三层（qkv、proj、fc1）上各约 10 µs，在 K = 3072 的 fc2 上 16 µs，每次前向共 555 µs，超过了 W4A4 GEMM 省下的 461 µs。仅这一项就让 SVDQuant 比 BF16 慢。

这个内核要处理的数据很少：K = 768 时读 0.35 MB（激活和 `proj_down`）、写 0.14 MB，K = 3072 时读 1.4 MB、写 0.47 MB；而且激活刚由上一个内核写出，还在 32 MB 的 L2 里。即使全部从 DRAM 读写（Thor 实测的读写混合带宽约 195 GB/s），K = 768 时也只要约 2.5 µs，实测 10 µs；K = 3072 时约 10 µs，实测 16 µs。它的耗时主要由固定延迟决定：

- **并行度不够**：内核把 128 行 × 256 列的工作单元分给常驻的 CTA。M = 197 只有 2 个 128 行块。r32 时 K = 768 只有 6 个单元，内核只能用 6 个 CTA（Thor 有 20 个 SM），K = 3072 时用 12 个 CTA。rank 64、128 时自动调优在 K = 768 上选了 2 个 CTA：多个 CTA 分担同一行块时，`x @ proj_down` 的部分和要经全局内存和原子计数器做跨 CTA 归约，在这么小的 M 上，归约的代价比多用 CTA 省下的时间还多。
- **步骤基本串行**：每个 CTA 只分到 1–4 个单元，内核内部的流水线（TMA 加载激活和 `proj_down`、量化、tensor core 算 `x @ proj_down`、写出码和 scale）几乎没有可以相互掩盖的工作，跨 CTA 归约还要等最后一个 CTA 到达后才能开始。
- **硬件利用率低**：ncu（block 0 的 8 个内核，每个内核前清空 L2）显示量化内核的内存吞吐只有峰值的 5.7–9.8%，SM 吞吐只有 2.6–7.1%，即大部分时间既没有在搬数据，也没有在计算。
- **单独一个内核本身就有成本**：Thor 上 CUDA Graph 里一个几乎不做事的内核也要约 1 µs（200 个连续的单元素加法内核，实测每个 0.98 µs），多出 48 个内核至少要约 50 µs。

量化内核的耗时几乎与 N 无关，所以对权重最小的层最不划算：proj（768×768）的 BF16 GEMM 只要 7.8 µs，SVDQuant 的量化内核就要 10.0 µs，这一层比 BF16 慢一倍。

### 5.4 原因三：低秩分支的开销随 rank 增长

rank 越大，量化内核里 `x @ proj_down` 的计算量、跨 CTA 归约的数据量和输出的 `D` 越大，GEMM 里 LoRA-up 要读的字节和 MMA 也越多：

| | r32 | r64 | r128 |
|---|---:|---:|---:|
| 48 个量化内核（µs） | 555 | 725 | 902 |
| 48 个 W4A4 GEMM（µs） | 466 | 464 | 525 |
| fc2 的量化内核（K = 3072，µs/次） | 16.0 | 21.0 | 32.4 |
| CUDA Graph 延迟（ms） | 1.62 | 1.80 | 2.04 |
| Δtop-1 vs FP32 | -0.47 | -0.33 | -0.33 |

TileLang 内核把 LoRA-up 按 64 的倍数补零存放，r32 读的 LoRA-up 字节与 r64 相同（qkv 层 0.29 MB，是 0.88 MB 4-bit 码的三分之一），所以 r32 和 r64 的 GEMM 一样快。从 r32 到 r128，延迟增加 0.41 ms，top-1 只提高 0.13 个点（在误差范围内）。

### 5.5 原因四：线性层以外的部分不变

BF16 前向 1560 µs 的内核时间中，有 624 µs（40%）在 SVDQuant 不涉及的内核上：patch embedding 卷积 195 µs，LayerNorm 143 µs，attention 141 µs，GELU 83 µs，残差加法、拼接等逐元素操作 62 µs。即使线性层完全不花时间，前向也最多比 BF16 快 2.4 倍。

其中 patch embedding 卷积由 cuDNN 的 `im2col4d_kernel` + `explicit_convolve_sgemm` 完成，0.23 GFLOP 用了 195 µs（约 1.2 TFLOPS），占 BF16 前向的 12%。它对 BF16 和 SVDQuant 一样，与量化无关，但改成 GEMM 实现对两者都有收益。

### 5.6 原因五：eager 模式下受 CPU 限制

eager 模式下每个算子都由 Python 发起。在完整模型中测得的每次调用的主机时间：BF16 `nn.Linear` 17 µs，`SVDQW4A4Linear` 88 µs。每次前向 12 个 Block 中 48 个线性层的主机时间合计为 0.85 ms 对 4.31 ms。SVDQuant 每次前向的 GPU 时间只有约 1.65 ms，所以 eager 下 GPU 大部分时间在等 CPU：eager 5.73 ms，CUDA Graph 1.62 ms。BF16 在 eager 下也受 CPU 限制（2.17 ms 对 1.52 ms），但程度轻得多。

主机时间主要花在 Python 代码上。用 cProfile 统计 197×2304×768 层的 500 次调用，每次调用包括：两次 `torch.cuda.current_stream()`（每发射一个内核一次，约占 cProfile 统计时间的 43%，cProfile 会高估纯 Python 调用的占比）、17 次把张量转成裸指针、4 次 `torch.empty` 分配输出、查调优配置和 scratch 缓冲区，以及经 TileLang 的 Cython 启动器发射两个内核。BF16 `nn.Linear` 是一个直接调用 cuBLAS 的 C++ 算子。CUDA Graph 重放时不执行 Python，这部分开销完全消失。

### 5.7 什么情况下 SVDQuant 能比 BF16 快

以下根据上面的实测数据推算，没有单独测量：

1. **把激活量化融合进产生激活的内核**（qkv、fc1 前的 LayerNorm，proj 前的 attention 输出，fc2 前的 GELU，后者可以和 fc1 的 epilogue 一起融合）。如果量化完全被这些内核吸收、不再有单独的内核和额外延迟，按现在的 GEMM 速度，一次前向约 1.08 ms，比 BF16 快约 1.4 倍。这是融合能达到的上限，也是 batch 1 下收益最大的一项。
2. **更大的 M**（更大的 batch 或分辨率）：量化内核的固定开销被摊薄，GEMM 进入计算受限区，NVFP4 的算力优势才起作用。此前在本机的多 batch 测量（[results/report.md](../results/report.md)）中，SVDQuant 只在 batch 100 时比 BF16 快（CUDA Graph 下 1.12–1.16 倍）。那组数据的精度受第 7 节的问题影响，延迟仍可参考。
3. **只量化权重（W4A16）**：batch 1 下 GEMM 受权重带宽限制，在 BF16 GEMM 内反量化 4-bit 权重可以得到同样的字节收益，且不需要激活量化内核。这不是 SVDQuant 的 W4A4 方案，精度和速度都需要另测。
4. **部署时使用 CUDA Graph**，或把 SVDQ 线性层的启动路径改成 C++（缓存 stream 和指针），否则 eager 开销占主导。
5. batch 1 下 rank 32 最快，r64、r128 的精度收益在误差范围内。

### 5.8 已实现的融合方案（目前最快）

按 5.7 第 1、4 项实现，代码在 [vit_svdq_fused.py](../vit_svdq_fused.py)（模型侧）和 [svdq_rowquant.py](../../../src/cache_dit/kernels/_tilelang/svdq_rowquant.py)（内核）。

**做了什么**

| 线性层 | 融合进量化内核的算子 | 被替换的内核 |
|---|---|---|
| qkv | 上一块 MLP 分支的残差加 + LayerNorm 1 | 加法、LN、量化器 |
| proj | 无（只量化注意力输出） | 量化器 |
| fc1 | 注意力分支的残差加 + LayerNorm 2 | 加法、LN、量化器 |
| fc2 | GELU（BF16 查表，与 `F.gelu` 逐位一致） | GELU、量化器 |

- 新的"行并行"量化内核：每个 CTA 处理 ≤16 个完整的行（M=197 时 13 行，20 个 CTA 刚好铺满 20 个 SM），LoRA-down 用 `mma.sync` 在共享内存里完成，没有跨 CTA 归约和全局内存计数器。旧量化器在 M=197 时的主要开销就是这个归约。
- 码与 scale 的算术和旧量化器相同。在真实激活上（block 0/3/7）码和 scale 与"PyTorch 算子 + 旧量化器"逐位一致，LoRA-down 相对差 ≤1e-4。
- GEMM 内核不变，仍用 `tuning/vitb_bs1.json`。
- 启动路径：`TLKernel.launcher()` 直接调用编译库入口，每次约 3.8 µs，原通用路径约 9.6 µs；用 `torch._C._cuda_getCurrentRawStream` 取 stream（0.09 µs，原 `current_stream()` 3.7 µs）；所有中间缓冲区按 M 预分配。
- `patch_embed_as_gemm`：16x16/stride-16 卷积在 BF16 下 cuDNN 选 im2col + sgemm，约 160 µs；改成 reshape + `addmm` 约 15 µs。这一项对 BF16 基线同样适用（BF16 的 PE GEMM 与 conv 输出的相对差 1.7e-2，top-1 一致率 100%，在 200 张图上测得）。
- 一次前向的内核数从约 600 个降到 115 个（每块 4 个量化 + 4 个 GEMM + 1 个注意力）。

**实测（r32 PTQ，batch 1，CUDA Graph，中位数）**

| 方案 | 延迟 (ms) |
|---|---:|
| BF16（原始 conv patch-embed） | 1.521 |
| SVDQuant r32 未融合 | 1.622 |
| SVDQuant r32 未融合 + PE GEMM | 1.441 |
| **SVDQuant r32 融合 + PE GEMM** | **1.099–1.109** |
| 融合方案 eager（无 Graph） | 1.19–1.20 |

nsys 一次前向 1125.5 µs，空隙只有 2.7 µs：W4A4 GEMM 478.6 µs（48 个，各约 10 µs），量化内核 464.4 µs（48 个），注意力 140.7 µs，其余约 40 µs。每块内每个内核的时间：LN+残差+量化 7.2 µs（qkv、fc1 各一次），proj 量化 5.4 µs，GELU+量化 19.0 µs，GEMM 6.1–14.1 µs。

- 比未融合的 SVDQuant 快 1.31 倍（1.441 → 1.10 ms，两者都用 PE GEMM）；比 BF16 的原始 1.521 ms 快 1.38 倍。
- **公平性**：BF16 基线没有同样用 PE GEMM 测过。PE GEMM 在 BF16 上预计也省约 145 µs，若如此 BF16 约 1.38 ms，融合方案的优势是约 1.25 倍。这一数字是推算，没有实测。
- 量化内核仍占 41%。剩下最大的一项是 fc2 前的 GELU+量化（19 µs，K=3072）：ncu 显示该内核 SM 的 ALU 管线占用 47–50%，是指令数受限，不是带宽受限。

**精度与一致性（已测范围）**

- 融合运行时逐次运行确定，CUDA Graph 与 eager 逐位一致。
- 50 张图上与未融合 SVDQuant 的 top-1 预测一致率 100%；200 张图上相对 FP32 的 logits 相对 L2 误差：未融合 0.2984，融合 0.2977（只换 PE GEMM 为 0.2984），在同一水平。
- 融合与未融合的逐块输出差异（相对于该块的更新量）为 4e-4 到 3e-2。原因是融合内核里残差加法、LayerNorm 的归约顺序与 PyTorch 内核不同，BF16 舍入后个别元素的量化码会翻转；这属于舍入级差异。
- **没有跑 49000 张的完整 top-1。** 融合方案的 ImageNet 精度尚未测，不能直接沿用第 2 节的数字。

**限制**：只支持 timm 的普通 ViT 块（pre-norm、无 layer scale、精确 GELU、无 QK norm），`runtime_kernel="tilelang"` 的 BF16 SVDQ 线性层，推理模式；LayerNorm 融合要求 K≤2048。M 取任意值，但行并行内核只在小 M（约 ≤ 16×SM 数）下比旧量化器有优势，大 batch 应继续用旧量化器。

## 6. 量化开销（batch 1）

| 配置 | 校准前向（1000 张，batch 1）s | 量化总时间 s | 量化的线性层 | 显存中的参数 (MB) |
|---|---:|---:|---:|---:|
| SVDQuant NVFP4 r32 PTQ | 7.0 | 28.5 | 48 | 139 |
| SVDQuant NVFP4 r64 PTQ | 7.0 | 28.5 | 48 | 152 |
| SVDQuant NVFP4 r128 PTQ | 7.0 | 28.7 | 48 | 190 |
| SVDQuant NVFP4 r32 DQ（无校准） | — | 21.4 | 48 | 139 |

- 量化总时间包括校准前向、48 层的 FP64 SVD 与打包，以及写出 checkpoint。DQ 不需要校准，21.4 s 主要花在 FP64 SVD 上。
- 每次前向读取的权重为 66–89 MB（BF16 为 173 MB），但显存中的参数为 139–190 MB（BF16 为 193 MB）：`SVDQW4A4Linear` 除了 TileLang 内核使用的权重包，还保留了原始 checkpoint 布局的张量。

## 7. 与此前多 batch 报告（`results/report.md`）的差异

此前 batch 100 的结果中，rank 32 / 64 的 SVDQuant top-1 比本报告低 1.6–3.4 个点（例如 r64 PTQ 为 81.32%，本报告为 84.72%），rank 128 没有差别。在 r32 的 fc1 形状上找到了一个原因：batch 100（M = 19700）时 fc1（19700×3072×768）用的 2-CTA W4A4 GEMM（`cta2=True`）有数据竞争。连续运行 8 次，每次输出都不同，每次有 12–27 个 128 行块（共 154 个）的相对误差约 20–28%。同样条件下（当前的 M = 19700 调优表），量化内核、同为 `cta2=True` 的 fc2 GEMM 和另外两个形状的 GEMM（`cta2=False`）都逐位一致。旧报告的运行早于调优表，所有形状都用默认的 `cta2=True`，其他形状是否也受影响、r128 为什么没有受影响，都没有进一步查。**这个问题已修复**：根因在 `block_N=256` 的 W4A4 GEMM epilogue，用于通知 MMA 可以覆盖共享 TMEM 列的 mbarrier `ovl_free` 只有一个，跑得快的 warpgroup（或 cta2 下的对端 CTA）提前为下一个 tile 到达，把当前 tile 的计数凑满，MMA 就在 epilogue 还没读完时覆盖了 TMEM。改为按 tile 奇偶用两个 barrier 后，M=19700 的四个形状重复 8 次逐位一致，5 种 GEMM 配置 × 5 种形状的压力测试全部与参考一致，46 个 TileLang 单元测试通过。旧的 batch 100 精度数字没有用修复后的内核重测。

batch 1 不受影响：M = 197 的调优配置全部是 `cta2=False`；48 层在真实激活上各重复运行 20 次，结果逐位一致，与 FP32 参考实现的相对 L2 误差不超过 0.9%；整个模型 batch 1 重复运行三次，logits 逐位一致。

另外，旧的预处理把短边缩放到 249（`round(224 / 0.9)`），timm 用的是 248（`floor`）。[prep_imagenet_val.py](../prep_imagenet_val.py) 现在直接调用 timm 的 eval transform。

## 8. 复现

```bash
# 数据缓存：timm eval transform，uint8 [50000, 224, 224, 3]，约 1 分钟
python bench/vit_svdq/prep_imagenet_val.py
# 每个配置一个进程，GPU 上不要有别的任务
for c in fp32 fp32_tf32 bf16 svdq_r32 svdq_r64 svdq_r128 svdq_r32_dq; do
  PYTHONPATH=src python bench/vit_svdq/eval_bs1.py $c
done
PYTHONPATH=src python bench/vit_svdq/report_bs1.py        # -> results_bs1/tables.md
# 第 5 节的时间分解
PYTHONPATH=src nsys profile -t cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi \
  --capture-range-end=stop -f true -o .tmp/nsys/svdq_r32 \
  python bench/vit_svdq/profile_bs1.py graph svdq_r32
python bench/vit_svdq/analyze_nsys.py .tmp/nsys/svdq_r32.nsys-rep
PYTHONPATH=src python bench/vit_svdq/profile_bs1.py host svdq_r32     # eager 主机开销
```

### 一键运行量化、推理、评测（融合方案）

脚本 [run_vit_svdq.py](../run_vit_svdq.py)：`quantize`（PTQ 校准并保存）、`eval`（ImageNet-val top-1/top-5，batch 1）、`latency`（BF16 与 SVDQuant 的单张延迟，eager 与 CUDA Graph）、`predict`（对图片文件分类）。需要先运行上面的 `prep_imagenet_val.py`。

```bash
# 量化 + 评测 + 测延迟，rank 32，融合运行时（默认）
PYTHONPATH=src python bench/vit_svdq/run_vit_svdq.py all --rank 32

# 分步：先量化并保存，之后复用检查点
PYTHONPATH=src python bench/vit_svdq/run_vit_svdq.py quantize --rank 64
PYTHONPATH=src python bench/vit_svdq/run_vit_svdq.py eval latency --rank 64

# 无校准的 DQ；使用未融合的原始前向；BF16 基线也用 GEMM patch embedding
PYTHONPATH=src python bench/vit_svdq/run_vit_svdq.py eval --rank 32 --dq
PYTHONPATH=src python bench/vit_svdq/run_vit_svdq.py eval latency --rank 32 --runtime plain
PYTHONPATH=src python bench/vit_svdq/run_vit_svdq.py latency --rank 32 --bf16-pe-gemm

# 对图片分类
PYTHONPATH=src python bench/vit_svdq/run_vit_svdq.py predict --rank 32 --images cat.jpg dog.jpg
```

检查点默认写到 `.tmp/vit_svdq_ckpt/svdq_r<rank>`（`--ckpt-dir` 可改）；GEMM 配置默认用 [tuning/vitb_bs1.json](../tuning/vitb_bs1.json)（M=197），可用环境变量 `CACHE_DIT_TL_SVDQ_CONFIGS` 覆盖。`--limit N` 只评测前 N 张，`--json 路径` 保存结果。


| 文件 | 内容 |
|---|---|
| [eval_bs1.py](../eval_bs1.py) | 评测一个配置（量化、精度、延迟），写出 `results_bs1/<配置>.json` 和 `<配置>_logits.npy` |
| [report_bs1.py](../report_bs1.py) | 由结果生成 [tables.md](tables.md) |
| [profile_bs1.py](../profile_bs1.py) | nsys / ncu 采集、主机开销、单内核下限、FP32 全量 50000 张核对 |
| [analyze_nsys.py](../analyze_nsys.py) | nsys 逐内核的时间分解 |
| [run_vit_svdq.py](../run_vit_svdq.py) | 量化、保存、推理、评测、延迟的一键脚本（融合方案） |
| [vit_svdq_fused.py](../vit_svdq_fused.py) | 融合运行时：量化融进 LayerNorm / GELU，patch embedding 改 GEMM |
| [profile/](profile/) | nsys、ncu 原始报告，时间分解和主机开销的 JSON |
