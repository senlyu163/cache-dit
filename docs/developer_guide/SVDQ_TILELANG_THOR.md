# SVDQuant W4A4 NVFP4 的 TileLang 实现（Jetson Thor）

本文记录在 Jetson Thor T5000 上用 TileLang 实现 SVDQuant W4A4 NVFP4 算子的工作：动机、硬件测量、设计思路、具体实现、与本项目手写 CuTe / CUTLASS 算子的对比结果、TileLang CUDA 后端与 CuTeDSL 后端的对比，以及迁移到其他项目时如何为新 shape 调优。代码位于 `src/cache_dit/kernels/_tilelang/`，基准与调优工具位于 `bench/kernels/tilelang/`、`tools/tilelang/`。

## 1. 背景与目标

SVDQuant 线性层的计算为（与 `csrc/kernels/svdq/cute/fp4/gemm/gemm_w4a4.cuh` 的约定一致）：

```text
x_s  = bf16(x / smooth)                                   # 平滑
A_q  = NVFP4(x_s)                                         # E2M1 码 + 每 16 个元素一个 UE4M3 scale
D    = bf16(x @ proj_down)                                # LoRA-down（proj_down 已除以 smooth）
out  = bf16( alpha * wcscales[n] * (A_q @ W_q^T) + D @ L1^T + bias[n] )
```

一个线性层因此分成两步：激活量化（读一遍 `x`，产出 4-bit 码、scale 和 `D`）与融合 GEMM（W4A4 主矩阵乘 + LoRA-up + 逐通道 scale + bias）。

目标：在 Thor（Blackwell，sm_110a，20 个 SM）上用 TileLang 实现 NVFP4 版本，推理效率超过本项目手写的 CuTe / CUTLASS 风格算子。只做 NVFP4：Blackwell 的 tcgen05 tensor core 没有 INT4 MMA，原有的 TileLang INT4 路径已删除。

### 1.1 对比基线

本项目现有的 NVFP4 算子（`csrc/kernels/svdq/cute/fp4/`、`csrc/kernels/fp4/`）是 SM120 内核，依赖 warp 级 `mma.sync ... kind::mxf4nvf4.block_scale`。在 Thor 上，ptxas 对 sm_110a 直接拒绝该指令（"Instruction 'mma with block scale' not supported on .target 'sm_110'"），源码里也用 `__CUDA_ARCH__ >= 1200` 把 GEMM 编成了 `trap`。因此在 Thor 上用下面两组算子作为"手写 CuTe / CUTLASS 风格"的基线：

| 基线 | 内容 |
|---|---|
| `cute-quant` | 本项目手写的 CuTe 激活量化器（`csrc/kernels/svdq/cute/fp4/quantize/`）。它的指令（SM80 `mma.sync` BF16、`cp.async`、`ldmatrix`、`cvt.e2m1x2`）在 sm_110a 上都存在，`bench/kernels/tilelang/cute_baseline/` 把源码复制出来、只把架构守卫放宽到 `>= 1000` 后编译，调度逻辑照搬 `svdq.cpp` 的 row-major 分支 |
| `cutlass-gemm` | CUTLASS 4.x 自带的 SM100 tcgen05 块缩放 NVFP4 GEMM（与 cuBLASLt 在 Thor 上调用的是同一类内核），在 4 种 tile / cluster 配置中取最快。只做主矩阵乘，不含 LoRA、wcscales、bias，是任何不做融合的设计的下界 |
| `cutlass-svdq` | 用 CUTLASS 完整实现 SVDQ 约定：cuBLAS BF16 算 LoRA-up `C = D @ L1^T`，再由 CUTLASS NVFP4 GEMM 的 EVT epilogue 做 `wcscales[n] * acc + C + bias[n]` |
| `cute+cutlass-e2e` | `cute-quant` + `cutlass-svdq`，即手写 CuTe / CUTLASS 的完整线性层 |
| `cublaslt-gemm` | `torch._scaled_mm` NVFP4（cuBLASLt），只做主矩阵乘 |
| `bf16-linear` | 未量化的 BF16 线性层（cuBLAS） |

## 2. Thor 硬件测量（优化动机）

设计之前先用微基准测了 Thor 的关键能力。GPU 时钟锁定在 1575 MHz，EMC 4266 MHz（LPDDR5X-8533，256 bit，理论 273 GB/s）。

| 项目 | 测量值 | 说明 |
|---|---|---|
| NVFP4 tcgen05 MMA 峰值 | 1031 TFLOPS | 单 CTA `M128 x N256 x K64` 每条 128 周期，20 SM 全满；单 CTA 即可跑满，不需要 2-CTA |
| BF16 `kind::f16` MMA | 258 TFLOPS | LoRA 项用它 |
| DRAM 只读 | 263 GB/s | 96% 理论值 |
| DRAM 只写 | 143–164 GB/s | `st.global`、`.cs`、`.wt`、256 bit 存储、TMA bulk store、`evict_first` 全部一样 |
| DRAM 读写混合（拷贝） | 约 195 GB/s | 读写各一半 |
| L2 → SM（TMA，数据常驻 L2） | 约 1.3–1.5 TB/s 全芯片 | 单个 SM 单独可到约 190 GB/s；GEMM 主循环在 ncu 下约为 L2 峰值的 75% |
| 可同时驻留的 cluster | 2-CTA：10 个（20 SM）；3：6 个（18 SM）；4：4 个（16 SM） | GPC 结构约为 8 + 6 + 6 个 SM |

用一个"同时读、同时写"的流式内核测出各算子的字节组合在 Thor 上的最短时间（读写比例与对应算子相同），作为后文的屋顶线：

| 场景（rank 32） | 读 MB | 写 MB | 纯流式最短时间 |
|---|---:|---:|---:|
| 量化 4096x3072 | 25.2 | 7.6 | 150 us |
| GEMM 4096x3072x3072 | 12.4 | 25.2 | 217 us |
| 线性层 4096x3072x3072（量化 + GEMM） | 37.6 | 32.8 | 379 us |
| GEMM 4096x12288x3072（MLP fc1） | 28 | 100.7 | 865 us |

由此得到的结论直接决定了设计：

1. **写带宽是 Thor 上的瓶颈**。纯写只有约 150 GB/s，而 BF16 输出是 GEMM 最大的数据流（4096x3072 的输出 25 MB）。对 K = 3072 的形状，GEMM 主要受输出写入限制，而不是受算力限制（主矩阵乘在峰值下只需约 75 us）。
2. **GEMM 主循环受 L2 → SM 带宽限制**。每个 128 x 256 输出块每个 256 K 的 stage 要搬 A 16 KB + W 32 KB + scale 6 KB，MMA 只需 512 周期，即每 SM 约 105 B/周期，而 L2 → SM 平均只有每 SM 约 45 B/周期。主循环提速主要靠减少从 L2 搬运的字节数（cluster 内共享 W）。
3. **只有 20 个 SM**。4096 行只有 32 个 128 行块，按"一个 CTA 处理一个行块"会出现 1.6 波、尾部 40% SM 空闲；量化器必须按工作量把 20 个 SM 均分。
4. **L2（32 MB）放得下一个线性层的大部分数据**。用缓存提示让"下一步要读的数据"留在 L2、让"只读一次"的数据先被淘汰，收益显著（见第 4 节）。
5. **2-CTA cluster 能用满 20 个 SM，4-CTA 只能用 16 个**。所以 cluster 固定为 2。

## 3. 设计与实现

### 3.1 数据布局

| 张量 | 布局 | 原因 |
|---|---|---|
| 4-bit 码（A 与 W） | 当 `K % 256 == 0` 时为分块布局：每个 128 行 x 256 K 的块（即 GEMM 的一个 TMA box）连续存放为 16 KB（`_layouts.tile_codes`）；否则为 row-major `[rows, K/2]` | row-major 下一个 box 是 128 段间隔 `K/2` 的 128 B，LPDDR5X 上读写效率差；分块后读写都是 16 KB 连续块 |
| 码的 scale | CUTLASS `Sm1xxBlkScaledConfig` 128x4 atom（每 128 行 x 64 K 一个 512 B atom） | atom 的字节序正好是 `tcgen05.cp.32x128b.warpx4` 的源顺序，一个 256 K 的 stage 是一个 2 KB 的 TMA box |
| LoRA-down `D` | `bf16 [M, R_pad]`，`R_pad = ceil(R/64)*64` | 一个 64 秩的块正好是一个 128 B 行，与 NVFP4 stage 的几何形状相同，可以复用 stage 缓冲 |
| LoRA-up | 加载时除以 `alpha * wcscales` 折叠（`_layouts.fold_lora_up`） | 这样 LoRA 的 BF16 MMA 与 NVFP4 MMA 累加到同一个 FP32 TMEM 累加器，epilogue 只乘一次 scale、只舍入一次 |

权重在加载时一次性转换（`prepare_nvfp4_pack_from_native`：复用 CuTe 的权重侧转换，再分块、折叠 LoRA-up、预计算 `rcp(smooth)`），推理路径上没有任何格式转换。激活 `qact` 对外是 `uint8 [M, K/2]` 的视图，分块时其存储覆盖 `ceil(M/128)*128` 行，属于量化器与 GEMM 之间的不透明格式。

### 3.2 激活量化器（`svdq_quant.py`）

一个持久化内核读一遍 `x`，产出码、scale atom 和 `D`：

- **均衡切分**：把 `ceil(M/128) x ceil(K/256)` 个"128 行 x 256 列"的工作单元切成 20 段等长的连续区间，每个 CTA 一段。M = 1024 时只有 8 个行块，也能用满 20 个 SM。
- **LoRA-down 的跨 CTA 归约**：一个行块的单元可能落在 2–3 个 CTA 上。每个 CTA 在 TMEM 里累加自己那部分 `x @ proj_down`（`tcgen05.mma kind::f16`，双缓冲），结束时把 FP32 部分和写入一个小的 scratch 并对该行块的计数器做原子加；最后到达的 CTA 按固定顺序求和（结果是确定性的）、写出 BF16 的 `D`，并把计数器清零留给下一次调用。不需要 memset，也不需要额外的 finalize 内核（CuTe 版需要这两步）。
- **流水线**：一个工作单元分 1/2/4 个 stage 加载（256/128/64 列，取能放下两级流水的最大值，`stage_k_for`）。warp 0 发 TMA，warp 1 发 LoRA-down MMA，8 个量化 warp 每个线程负责"一行的 64 列"，用 `ld.shared` 读 swizzle 后的 stage（避免走 generic 访问的长延迟路径），平滑、求 amax、量化，算术与 native / CuTe 量化器相同（`rcp(smooth)` 预先算好，`x * rcp` 与 `__fdividef` 位级相同；`scale = min(amax / 6, 448)`，`rcp.approx` 求倒数，`cvt.rn.satfinite` 转 E2M1 / UE4M3）。ncu 显示上一版量化 warp 约 67% 的停顿在等 L1TEX，其中包括用 generic 指针读共享内存，这是改用 `ld.shared` 的原因之一。
- **整行写出**：码与 scale 先写入共享内存的暂存块，每个单元由一个线程发两次整行 TMA store（16 KB 码 + 2 KB atom）。比 256 个线程各自写 32 B / 4 B 快约 12%，分块布局再快约 6–10%。
- **缓存提示**：`x` 用 `evict_first` 读（只读一次），码与 scale 用 `evict_last` 写，让紧接着运行的 GEMM 从 L2 读到 A。这一项使线性层端到端从 405 us 降到 348 us（4096x3072x3072）。

### 3.3 融合 GEMM（`svdq_nvfp4.py`）

持久化、warp 特化、每个 SM 一个 CTA，2-CTA cluster：

- **2-CTA MMA（`tcgen05.mma.cta_group::2`）**：一对 CTA 计算 256 x 256 的块，每个 CTA 只加载自己的 128 行 A 和 W 块的一半（128 行），另一半由硬件从对端 CTA 的共享内存读取。每个 CTA 的 stage 从 54 KB 降到 38 KB。4096x3072x3072 上 GEMM 从 213 us（1-CTA + W multicast）降到 200 us；K = 12288 时两者持平，那里主循环受 L2 总带宽限制。TileLang 原生支持 2-CTA 的 TMA（`tma_load_2sm`，信号到 leader CTA 的 barrier）和 TMEM 分配；NVFP4 块缩放 MMA、scale factor 拷贝（`tcgen05.cp.cta_group::2`）和提交由 `_ptx.py` 中的内联 PTX 发射。
- **NVFP4 MMA**：TileLang 原生的块缩放 GEMM 只支持 `kind::mxf8f6f4`（E8M0、32 元素一组），不支持 NVFP4 所需的 `kind::mxf4nvf4.block_scale.block16`（UE4M3、16 元素一组），所以 MMA 部分是内联 PTX；TMA、mbarrier、TMEM 分配、warp 角色、tile 调度都由 TileLang 管理。
- **重叠的 TMEM 累加器**：BN = 256 时一个累加器占 256 列，512 列的 TMEM 放不下两个累加器加 scale 区。参照 CUTLASS 的 overlapping accumulator，两个槽位放在 `[0, 256)` 和 `[192, 448)`，scale 区在 `[448, 512)`。epilogue 先取走两个槽位共享的 64 列，然后立刻放行 MMA warp，下一块的 MMA 与本块其余 192 列的转换、写出并行。上一版只有一个累加器，每块结束时 MMA 流水线要等 epilogue 把整个累加器读出。
- **LoRA 融合**：LoRA-up 作为 K 循环后追加的 stage，复用 stage 缓冲，用 `kind::f16` MMA 累加进同一个累加器。超过实际秩的 K16 块跳过。
- **epilogue**：两个 warpgroup 各负责 128 列，`tcgen05.ld` 取 64 列，做 `acc * s[n] + bias[n]`（一次 FMA，与参考实现的舍入一致），转 BF16，每个线程用 4 条 256 bit 存储直接写出自己那一行的 128 B，带 L2 `evict_first`。输出是最大、且 GEMM 不会再读的数据流；不加提示时它会把 A / W 挤出 L2，4096x3072x3072 从 199 us 变成 234 us。
- **tile 顺序**：按形状选择被重复读取、需要常驻 L2 的那个操作数：`raster="n"`（N 方向最快，W 按 M 面板重读，A 只读一次）或 `raster="m"`（A 按 N 面板重读）。被重读的操作数用 `evict_last`，另一个用默认策略。对 `evict_first` 要谨慎：它会让上一个内核留下的脏行比本内核的数据活得更久。原实现在 N = 12288 时 W 被反复从 DRAM 读入 190 MB（理想值 28 MB），GEMM 用了 1701 us；改后为 820–870 us。

### 3.4 集成

- `SVDQW4A4Linear(runtime_kernel="tilelang")`（`quantization/svdquant/wNa4.py`）：加载 state dict 时一次性构建权重包；`forward` 不做 256 行填充（TMA 自动处理尾部），支持 `output=` 直接写入。合并 main 时这部分集成丢失了，本次已恢复。
- `QuantizeConfig(svdq_kwargs={"runtime_kernel": "tilelang"})`：只接受 NVFP4，`svdq_int4_*` 会报错。
- `torch.ops.cache_dit_tilelang.svdq_quantize_w4a4 / svdq_gemm_w4a4`：注册为 custom op（带 fake 实现，`torch.compile` 视为不透明），内核在当前 stream 上发射，可以被 CUDA graph 捕获（有单测）。
- `alloc_quant_outputs` + `out=`：允许使用静态缓冲区。

### 3.5 Thor 自动调优

`cache_dit.kernels._tilelang.autotune`（命令行 `cache-dit-svdq-autotune`）在接近推理的条件下测量：多个独立层（各自的激活、权重和输出）轮流执行，层数取到轮换的总数据量和其中的权重都至少是 L2 的 3 倍，这样一个层再次运行时，它上一次留在 L2 里的数据已经被换出，与模型里两次调用之间隔着许多别的层的情况一致。GEMM 紧跟在自己的量化器之后运行；每个候选配置录成一张 CUDA graph，同一 shape 的所有候选轮流重放，每次计时前用一次只读遍历把 L2 换成干净数据，取中位数。

搜索分三步，目标都是"量化 + GEMM"的总时间：先在默认量化器下比较所有 GEMM 候选；再用各 shape 最快的 GEMM 比较量化器候选，同一个量化器 shape（M、K、rank 相同）被多个 GEMM 使用时，按各 shape 的调用次数加权求和；最后把默认组合与"默认量化器 + 前 3 名 GEMM""选中的量化器 + 前 3 名 GEMM"放在同一批里重测，取加权总时间最短的一组。两者确实可能不同，例如量化器的 `evict_last` 单独测更慢，端到端却快 14%。每个候选的输出都与默认配置的输出比较，默认配置本身先与 PyTorch 参考结果比较，结果不一致的候选不会被选中。

调优结果写入调优表，键为 `kind|N|K|R|M`，M 是调优时的 token 数；cache-dit 自带 Thor 表 `src/cache_dit/kernels/_tilelang/configs/thor_sm110.json`。查表时取同一 `(kind, N, K, rank)` 下 M 最接近（按对数）的条目，且只在 M 相差不超过 2 倍时使用；其余情况使用 `_tuning.py` 中由同一组测量推出的规则。为新项目调优的方法见第 7 节。

## 4. 优化过程

下表是开发过程中在同一次测量里做的 A/B 对比（rank 32；只改表中这一项，其余不变）。这些测量用的是单独运行内核、输入和输出缓冲区固定的简化方法，绝对值比第 5 节的推理条件偏小，只用来看每一项的相对作用；版本间的整体对比见 5.3 节。

| 改动 | 测量对象 | 前 | 后 |
|---|---|---:|---:|
| GEMM：N 很大时改为 M 方向优先的 tile 顺序（`raster="m"`，面板 4 个 N 块），替代 N 方向优先 | 4096x12288x3072 GEMM | 1331 us | 858 us |
| GEMM：输出写 `evict_first` | 4096x3072x3072 GEMM | 234 us | 199 us |
| GEMM：2-CTA MMA，替代 1-CTA + W multicast | 4096x3072x3072 GEMM | 213 us | 200 us |
| GEMM：分块码布局，替代 row-major（单独测时 4096x3072x3072 反而从 192 us 变成 201 us，K = 12288 持平） | 4096x12288x3072 GEMM | 870 us | 839 us |
| 量化：整行 TMA 暂存写出，替代逐线程直接写 | 4096x12288 量化 | 966 us | 859 us |
| 量化：分块码布局，替代 row-major | 4096x12288 量化 | 844 us | 760 us |
| 线性层：量化器 `x` 用 `evict_first`、码用 `evict_last`，替代默认策略 | 4096x3072x3072 量化 + GEMM | 405 us | 348 us |

几个试过但没有采用的方向：

- **4-CTA cluster（W multicast 给 4 个 CTA）**：L2 字节数少 25%，但只能用 16 个 SM，且 multicast 全部由一个 CTA 发射，K = 12288 的主循环（不写输出）从 607 us 变成 717 us。
- **PDL（`griddepcontrol`）**：让 GEMM 的前导（barrier 初始化、TMEM 分配）与量化器的尾部重叠。在 3 个形状上端到端变化在 ±4% 以内、方向不一致，没有保留。
- **量化与 GEMM 融合为一个内核**：GEMM 每个 N 块都需要整段量化后的 A，在 GEMM 里重算量化代价太大；空间切分（部分 SM 量化、部分 SM 做 GEMM）按第 2 节的混合带宽估算，上限只有约 5%，复杂度却很高，没有实现。
- **双缓冲旋转 scale-factor 区**：`tcgen05.cp` 与 `tcgen05.mma` 由同一线程按序执行，单个 scale 区即可，省出的 TMEM 用于重叠累加器。

## 5. 结果

### 5.1 测试方法

`bench/kernels/tilelang/bench_svdq_tilelang_thor.py`，Jetson Thor T5000，rank 32，BF16。每个形状用项目自己的 PTQ 路径量化同一个随机 `nn.Linear`，所有实现消费同一份量化权重。为了贴近真实网络，4 个独立的层（各自的权重、输入和输出缓冲区）轮流执行，权重和激活都不常驻 L2；每一行是一张 CUDA graph（3 轮 x 4 层），多行轮流重放 7 次取中位数。CUTLASS 行取 4 种 tile / cluster 配置中最快的一种。

这一点对 Thor 很重要：如果每次调用都写同一块输出缓冲区（例如让 PyTorch 的缓存分配器在 graph 里复用同一块内存），下一次调用会在脏行写回 DRAM 之前覆盖它，写入代价被隐藏，量化器会显得快约 1.6 倍、线性层快约 1.35 倍。

### 5.2 与 CuTe / CUTLASS 基线对比（单位 us）

| 形状 (MxNxK) | tilelang-quant | cute-quant | tilelang-gemm | cutlass-gemm（不含 LoRA） | cublaslt-gemm（不含 LoRA） | cutlass-svdq | tilelang-e2e | cute+cutlass-e2e | bf16-linear |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1024x3072x3072 | 45.7 | 68.2 | 75.0 | 92.6 | 75.4 | 132.5 | 115.2 | 223.8 | 251.1 |
| 4096x3072x3072 | 205.8 | 283.3 | 215.7 | 220.9 | 228.4 | 633.6 | 351.4 | 938.6 | 804.1 |
| 4096x9216x3072 | 206.7 | 283.1 | 627.0 | 719.2 | 654.1 | 1922.1 | 697.9 | 2242.1 | 2724.7 |
| 4096x12288x3072 | 205.9 | 279.0 | 831.8 | 930.0 | 834.2 | 2488.0 | 908.8 | 2788.8 | 3771.0 |
| 4096x3072x12288 | 851.4 | 795.1 | 743.6 | 756.2 | 782.6 | 1132.2 | 1314.0 | 1961.1 | 6130.4 |
| 4608x3072x3072 | 240.0 | 315.4 | 247.4 | 315.8 | 252.3 | 764.2 | 398.3 | 1073.4 | 891.7 |

加速比（大于 1 表示 TileLang 更快）：

| 形状 | 量化 vs CuTe | GEMM vs CUTLASS（不含 LoRA） | GEMM vs CUTLASS SVDQ | 线性层 vs CuTe+CUTLASS | 线性层 vs BF16 | TileLang GEMM TFLOPS |
|---|---:|---:|---:|---:|---:|---:|
| 1024x3072x3072 | 1.49x | 1.24x | 1.77x | 1.94x | 2.18x | 258 |
| 4096x3072x3072 | 1.38x | 1.02x | 2.94x | 2.67x | 2.29x | 358 |
| 4096x9216x3072 | 1.37x | 1.15x | 3.07x | 3.21x | 3.90x | 370 |
| 4096x12288x3072 | 1.36x | 1.12x | 2.99x | 3.07x | 4.15x | 372 |
| 4096x3072x12288 | 0.93x | 1.02x | 1.52x | 1.49x | 4.67x | 416 |
| 4608x3072x3072 | 1.31x | 1.28x | 3.09x | 2.70x | 2.24x | 352 |

- **完整线性层**比手写 CuTe + CUTLASS 的组合快 1.49–3.21 倍，比 BF16 线性层快 2.2–4.7 倍。
- **融合 GEMM** 在包含 LoRA-up、wcscales 和 bias 的情况下，6 个形状都快于不做这些工作的 CUTLASS 纯 GEMM（1.02–1.28 倍），也不慢于 cuBLASLt；与完整实现 SVDQ 约定的 CUTLASS 组合相比快 1.5–3.1 倍。CUTLASS 组合慢在多出来的 LoRA 中间结果：cuBLAS 写一遍 `[M, N]` BF16，EVT epilogue 再读一遍，在 Thor 的写带宽下这比主矩阵乘还贵。
- **量化器**在 5 个形状上比 CuTe 版快 1.31–1.49 倍；K = 12288 时单独测量慢 7%。原因是为了线性层整体最快，码用 `evict_last` 写回（28.8 MB 码几乎占满 32 MB L2，量化器自身因此变慢，但 GEMM 从 L2 读到 A，整个线性层仍快 1.49 倍）。

与第 2 节的屋顶线对照（4096x3072x3072）：GEMM 215.7 us，同样读写字节的纯流式内核最短为 217 us，已在 DRAM 极限上；线性层 351.4 us，低于按"码写回 DRAM 再读回"计算的 379 us，因为码留在了 L2；量化器 205.8 us，为流式下界 150 us 的 73%，是剩余的主要差距。

### 5.3 与上一版 TileLang 实现对比

用 `bench/kernels/tilelang/bench_tilelang_versions.py` 对两个版本做同样的测量（随机 NVFP4 权重包，4 个独立层轮流执行，每次调用写新的、保持存活的输出缓冲区；缓冲区策略与 5.2 不同，所以数值不能与 5.2 直接比较）。上一版为提交 `6a562550`：

| 形状 | 量化 | GEMM | 线性层 |
|---|---|---|---|
| 1024x3072x3072 | 47.3 → 52.4 us（0.90x） | 87.8 → 74.2 us（1.18x） | 113.8 → 99.6 us（1.14x） |
| 4096x3072x3072 | 224.0 → 205.6 us（1.09x） | 229.1 → 216.1 us（1.06x） | 400.4 → 285.9 us（1.40x） |
| 4096x9216x3072 | 221.5 → 205.9 us（1.08x） | 1112.1 → 645.2 us（1.72x） | 1322.5 → 707.8 us（1.87x） |
| 4096x12288x3072 | 222.7 → 202.5 us（1.10x） | 1696.5 → 820.8 us（2.07x） | 1910.4 → 839.8 us（2.27x） |
| 4096x3072x12288 | 922.0 → 845.6 us（1.09x） | 854.7 → 765.3 us（1.12x） | 1775.5 → 1330.0 us（1.33x） |
| 4608x3072x3072 | 260.0 → 231.4 us（1.12x） | 251.7 → 237.5 us（1.06x） | 461.1 → 316.2 us（1.46x） |

上一版在 N 较大时 W 被反复从 DRAM 读入，是 GEMM 提升最大的形状；M = 1024 时单独测量的量化器略慢于上一版（上一版每个 128 行块一个 CTA，只用 8 个 SM，本例中被 L2 掩盖），但线性层整体更快。

### 5.4 精度

所有形状上，TileLang 输出与 FP32 参考（按 native / CuTe 约定逐步计算的 SVDQ 结果）的相对 L2 误差为 2.62e-3–2.68e-3，余弦相似度 0.999997，与 CUTLASS SVDQ 组合完全同级（2.62e-3–2.68e-3），二者之间的差为 1.1e-3–1.2e-3，都只是 BF16 输出舍入。与未量化的 BF16 层相比，余弦相似度为 0.9898–0.9900，即 NVFP4 W4A4 本身的量化误差。量化器的 scale 与参考逐位相同，码只有不到 0.02% 落在舍入边界上（`rcp.approx` 与 IEEE 除法的差别），LoRA-down 的相对误差约 1e-4。

## 6. TileLang CUDA 后端与 CuTeDSL 后端对比

TileLang 0.1.15 除了 CUDA 后端（生成 CUDA C++，nvcc 编译）还有 CuTeDSL 后端（生成 CuTe DSL Python，经 MLIR / NVVM 编译）。两者共用同一条 TileLang lowering 流水线，所以同一个 TileLang 程序在两个后端得到的是同一份 TIR，差别只在最后的代码生成和运行时库。本节用第 3 节的两个内核比较两个后端。

### 6.1 方法

- **同一份程序**：两个后端编译完全相同的 `make_quantize_w4a4` / `make_gemm_w4a4_fp4`（Thor 调优配置）。
- **内联 helper**：CuTeDSL 后端不处理 `T.import_source` 的 C++ 代码，`T.call_extern("handle", "svdq_tl_...")` 在生成的 Python 模块里变成同名函数调用。`src/cache_dit/kernels/_tilelang/_cutedsl.py` 逐个重写了 `_ptx.py` 里的 helper：发出与 C++ 版相同的 PTX 指令（相同的舍入模式和访存宽度），编译后注入生成的模块。
- **依赖**：TileLang 的 CuTeDSL 后端要求 `nvidia-cutlass-dsl >= 4.7`，项目环境里是 4.5.1。测试时把 4.8.1 装到独立目录（`pip install --no-deps --target .tmp/cutedsl48 ...`），通过 `PYTHONPATH` 使用，没有改动原环境。
- **在 Thor 上跑通 CuTeDSL 后端需要的修正**（`_cutedsl.apply_thor_compat`，只在进程内生效）：
  1. TileLang 的 CuTeDSL TMA 封装只接受 `sm_110`，而 Thor 的内核按 `sm_110a`（tcgen05 需要的架构专用目标）编译，所有 TMA 操作都报 `invalid arch`。修正：接受 `sm_110a`。
  2. `T.make_tensor_from_addr` 的缓冲区在生成代码里被绑定为指针，却按 `.iterator` 访问（GEMM 的 TMEM 分配 witness 会触发 `AttributeError`）。修正：给指针补一个返回自身的 `.iterator`。
  3. 对端 CTA 的 mbarrier arrive：CuTe DSL 原语默认生成 `mbarrier.arrive.release.cluster.shared::cluster`，SASS 里每次 arrive 前都有 `MEMBAR.ALL.GPU`。2-CTA GEMM 的生产者每个 K stage arrive 一次，epilogue 在写完输出后 arrive 一次，所以 GEMM 慢 16–31%（4096x3072x3072：283.5 us 对 216.0 us；4096x12288x3072：959.9 us 对 825.3 us）。TileLang 的 CUDA 后端和 CUTLASS 的 `ClusterBarrier::arrive(cta_id)` 都用 `mbarrier.arrive.shared::cluster`（CTA 范围的 release），修正为同样的指令后 GEMM 与 CUDA 后端持平。TileLang 自带的 2-CTA tcgen05 BF16 GEMM 示例也是如此：修正前 1304 us 对 871 us，修正后 863 us 对 861 us（4096x3072x3072）。
  4. 启动方式：CUDA 后端对每个内核都设置 `programmaticStreamSerializationAllowed`，CuTeDSL 后端只对 cluster 内核和调用了 `T.pdl_sync` 的内核设置。为了只比较代码生成，CuTeDSL 侧也统一设置（`compile_prim_cutedsl(pdl_launch=True)`）。这一项对量化器的影响为 2–4 个百分点。
- **正确性**：所有测试形状上两个后端的输出逐位相同（码、scale、LoRA-down、GEMM 输出），包括 M 不是 128 倍数（77、300、1000）、非分块的 K（704、3136）、rank 0/16/32/48/64/128 和 3 种 GEMM 配置。`tests/kernels/test_svdquant_tilelang_cutedsl.py` 有 20 个用例（CuTeDSL 不可用时跳过）。
- **计时**：`bench/kernels/tilelang/bench_tilelang_backends.py`，与 5.1 节相同的方法（4 个独立层轮流执行、每行一张 CUDA graph、多行轮流重放），下表为 3 次运行的平均值。

### 6.2 结果（单位 us，rank 32）

| 形状 (MxNxK) | 量化 CUDA | 量化 CuTeDSL | GEMM CUDA | GEMM CuTeDSL | 线性层 CUDA | 线性层 CuTeDSL | 线性层 CuTeDSL / CUDA（3 次范围） |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1024x3072x3072 | 38.5 | 41.2 | 72.2 | 69.5 | 111.9 | 114.3 | 1.021（1.006–1.037） |
| 4096x3072x3072 | 205.5 | 210.0 | 215.2 | 212.2 | 348.2 | 353.0 | 1.014（1.009–1.018） |
| 4096x9216x3072 | 203.9 | 211.8 | 639.3 | 635.1 | 725.9 | 711.7 | 0.980（0.959–0.999） |
| 4096x12288x3072 | 202.5 | 210.0 | 830.4 | 828.0 | 914.6 | 908.2 | 0.993（0.972–1.013） |
| 4096x3072x12288 | 803.9 | 818.7 | 737.9 | 755.0 | 1275.5 | 1269.7 | 0.995（0.986–1.002） |
| 4608x3072x3072 | 231.2 | 234.9 | 237.0 | 233.1 | 386.5 | 390.6 | 1.011（1.007–1.013） |

- **完整线性层**（量化 + GEMM）在两个后端之间的差别在 ±2.1% 以内，3 个形状上 CUDA 略快，3 个形状上 CuTeDSL 略快，其中两个的范围跨过 1.0，与运行之间的波动（1–4%）同一量级。
- **单独的 GEMM**：K = 3072 的形状上 CuTeDSL 快 0.3–3.7%，K = 12288 时慢 2.3%。
- **单独的量化器**：CuTeDSL 在所有形状上慢 1.6–7%。M = 2048 时差距最大（rank 32 约 8%）：ncu 下 CuTeDSL 版的内核时间长 5–7%，每线程 101 个寄存器（CUDA 版 126 个），指令少 7%，但 barrier 等待更多。
- **按内核混用**（CUDA 量化器 + CuTeDSL GEMM）的线性层为 CUDA 的 0.990–1.019 倍，没有收益：GEMM 单独测量时的优势在紧跟量化器运行时消失了。
- **冷编译时间**（量化器 + GEMM，不用缓存）：CUDA 15–16.5 s，CuTeDSL 约 10 s。

### 6.3 结论

在 Thor 上，这两个内核用两个后端得到逐位相同的结果，端到端性能相同（±2%），没有哪个后端或组合稳定更快。因此默认保持 CUDA 后端：它不需要额外依赖（项目环境的 cutlass-dsl 版本低于 CuTeDSL 后端的要求），不需要进程内修正，helper 也保持为普通 C++。CuTeDSL 后端可以作为备选（冷编译快约 1.5 倍），但在 Thor 上必须带上 6.1 节的修正，其中对端 arrive 的修正决定了 2-CTA GEMM 是否慢 16–31%。

## 7. 在新项目上使用：针对新 shape 调优

内核按 `(M, N, K, rank)` 编译，最优的启动配置（tile 顺序、面板宽度、2-CTA 或 cluster、流水级数、L2 策略、量化器的 stage 宽度和 CTA 数）也随 shape 变化。迁移到其他模型时，按下面三步为它的 shape 调优。

### 7.1 收集 shape

M 是每次调用的 token 数（batch × 序列长度），N、K 是线性层的输出、输入维度。可以直接列出，也可以录一次真实推理：在 `record_shapes()` 里运行的每次 TileLang SVDQ GEMM 都会被记下 shape 和调用次数，调用次数在调优时作为权重。

```python
from cache_dit.kernels._tilelang.autotune import record_shapes, tune

with record_shapes() as rec:
  pipe(prompt, height=1024, width=1024)   # 任意一次 eager 推理（每种分辨率 / batch 各跑一次）
rec.save("svdq_shapes.json")               # 可选，供命令行使用
```

CUDA graph 重放不执行 Python，不会被记录；录制时请用 eager 模式（或在捕获 graph 的那一次运行时录制）。

### 7.2 调优

```python
report = tune(rec)          # 也接受 [(M, N, K, rank), ...] 或 ["4096x5120x5120:32", ...]
print(report.table())
```

```bash
cache-dit-svdq-autotune --shapes-file svdq_shapes.json
cache-dit-svdq-autotune --shape 4096x5120x5120 --shape 4096x13824x5120 --shape 4096x5120x13824 --rank 32
cache-dit-svdq-autotune --shape 4096x5120x5120:32 --show   # 查看当前会用哪个配置、来自哪里
cache-dit-svdq-autotune --list                             # 列出当前生效的调优条目
```

候选内核先由多个子进程并行编译进 TileLang 的磁盘缓存（`--jobs`，默认为 CPU 核数的一半，最多 8 个），之后在主进程里计时。完整模式每个 shape 约有 15–35 个 GEMM 候选、8–15 个量化器候选；`--quick` 只保留约三分之一。`--trials`、`--layers`、`--limit` 控制计时次数、轮换层数和每个内核的候选数上限，`--no-write` 只报告不写表。

本机实测（Jetson Thor，rank 32，与第 5 节同样的端到端口径）：

| shape (MxNxK) | 默认配置 us | 调优后 us | 加速 |
|---|---:|---:|---:|
| 4096x5120x5120 | 705.5 | 703.6 | 1.003x |
| 4096x13824x5120 | 1695.0 | 1550.1 | 1.093x |
| 4096x5120x13824 | 1975.6 | 1939.7 | 1.018x |
| 256x512x512（`--quick`） | 15.7 | 13.3 | 1.183x |

前三个 shape 第一次调优用了 187 s（120 个内核，7 个编译进程）；内核已在缓存中时重跑只需 41 s。

### 7.3 结果的存放和生效

调优结果默认合并进本机、本 GPU 的用户表 `~/.cache/cache_dit/tilelang_svdq/<GPU>.json`（目录可用 `CACHE_DIT_TL_SVDQ_CACHE_DIR` 改），之后的进程会自动加载。`--out` / `tune(out=...)` 写到指定文件，比如放进新项目的仓库里随项目分发；用 `CACHE_DIT_TL_SVDQ_CONFIGS=/path/a.json:/path/b.json`（排在前面的优先）或 `_tuning.register_configs(path)` 启用。

同一个键在多个来源中都有时，优先级从高到低为：`register_configs()` 注册的表、`CACHE_DIT_TL_SVDQ_CONFIGS` 列出的文件、用户表、cache-dit 自带的 Thor 表。每张表都记录了调优时的 GPU（计算能力和 SM 数），与当前 GPU 不符的表会被忽略，所以在别的设备上必须重新调优。

### 7.4 注意事项

- 调优条目也用于与调优 M 相差不超过 2 倍的 M。M 越接近调优时的值，配置越可靠，所以实际会用到的每种 token 数都应该调优一次。
- 内核按 shape 编译：推理时每遇到一个新的 M，首次调用都要编译一次（每个内核约 7–15 s），之后从 TileLang 缓存加载。调优会把录到的 shape 用到的内核（包括有无 bias 的版本）提前编好。
- 不支持的 shape（`N % 128`、`K % 64`、`rank % 16` 不为 0，或 rank > 256）会在调优前报错。
- 调优时 GPU 上不要有别的进程：Thor 的 CPU 与 GPU 共用 LPDDR5X，别的负载会影响受带宽限制的内核计时；有其他 GPU 进程时调优器会给出警告。
- cache-dit 自带的 Thor 表用 `tools/tilelang/autotune_svdq_thor.py` 更新，它与 `cache-dit-svdq-autotune` 相同，只是 `--out` 默认指向 `configs/thor_sm110.json`。

## 8. 使用与复现

```python
from cache_dit import QuantizeConfig
config = QuantizeConfig(quant_type="svdq_nvfp4_r32_dq",
                        svdq_kwargs={"runtime_kernel": "tilelang"})
```

```bash
# 单测（CPU 布局测试 + Thor 上的内核 / 模块测试）
PYTHONPATH=src python -m pytest -q tests/kernels/test_svdquant_tilelang.py
# 基准（5.2 节的表）
PYTHONPATH=src python bench/kernels/tilelang/bench_svdq_tilelang_thor.py --json .tmp/svdq_thor.json
# 与上一版对比（5.3 节的表）
mkdir -p /tmp/cache-dit-old && git archive 6a562550 src | tar -x -C /tmp/cache-dit-old
python bench/kernels/tilelang/bench_tilelang_versions.py --src /tmp/cache-dit-old/src --tag old --shape 4096x3072x3072
python bench/kernels/tilelang/bench_tilelang_versions.py --src src --tag new --shape 4096x3072x3072
# CUDA 后端与 CuTeDSL 后端对比（第 6 节；cutlass-dsl >= 4.7 装在 .tmp/cutedsl48）
PYTHONPATH=.tmp/cutedsl48/nvidia_cutlass_dsl/dsl_packages:.tmp/cutedsl48:src \
    python bench/kernels/tilelang/bench_tilelang_backends.py --json .tmp/backends.json
PYTHONPATH=.tmp/cutedsl48/nvidia_cutlass_dsl/dsl_packages:.tmp/cutedsl48:src \
    python -m pytest -q tests/kernels/test_svdquant_tilelang_cutedsl.py
# 为新 shape 调优（第 7 节；写入本机用户表，--out 可指定文件）
PYTHONPATH=src python -m cache_dit.kernels._tilelang.autotune --shape 4096x5120x5120 --rank 32
# 自动调优相关测试
PYTHONPATH=src python -m pytest -q tests/kernels/test_svdquant_tilelang_autotune.py
# 更新 cache-dit 自带的 Thor 表（configs/thor_sm110.json）
PYTHONPATH=src python tools/tilelang/autotune_svdq_thor.py --shape 4096x3072x3072 --rank 32
# 演示
PYTHONPATH=src python examples/svdq_tilelang/demo_w4a4_linear.py
```

首次调用会 JIT 编译内核（每个形状 / 配置约 10–20 秒），之后命中 TileLang 磁盘缓存（`~/.tilelang/cache`）。

## 9. 限制与后续工作

- 只支持 BF16、`rank % 16 == 0`、`N % 128 == 0`、`K % 64 == 0`；不支持 `fused_mlp` 与 GLU 门控融合。
- **MLP 融合**的潜力最大：fc1 的 epilogue 直接输出 fc2 的 NVFP4 码、scale 与 LoRA-down 部分和，可以省掉 100 MB 的 BF16 中间结果写读（4096x12288 时），按第 2 节的带宽估算 MLP 可快约 2 倍。
- 量化器离流式下界还有约 27% 的差距（4096x3072：205.8 us 对 150 us）；K = 12288 时单独测量比 CuTe 版慢 7%，CuTe 版的小 CTA、列带顺序在该形状上更快，值得借鉴。
