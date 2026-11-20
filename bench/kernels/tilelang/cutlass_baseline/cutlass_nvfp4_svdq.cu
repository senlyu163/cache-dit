// CUTLASS 4.6.1 SM100-family block-scaled NVFP4 GEMM baseline for Jetson Thor (sm_110a).
//
// Benchmark-only extension (bench/kernels/tilelang): the project's CuTe SVDQ GEMM is an SM120
// kernel (warp-level block-scaled mma.sync) and traps on sm_110, so this file instantiates the
// stock CUTLASS tcgen05 block-scaled GEMM (the kernel family cuBLASLt also dispatches to on Thor)
// with the operand formats of the TileLang path:
//   A [M, K/2] / B [N, K/2]: row-major E2M1 (K-major), low nibble = even k;
//   SFA / SFB: UE4M3 per 16 K in the CUTLASS Sm1xxBlkScaledConfig 128x4 atoms;
//   D [M, N] BF16 row-major.
// Two epilogues:
//   plain: D = alpha * acc + beta * C                     (scalar alpha / beta)
//   svdq:  D = wcs[n] * acc + 1 * C + bias[n]            (PerColLinCombPerColBiasEltAct, Identity)
// For the SVDQ contract C is the LoRA-up term D_lora @ L1^T computed by a separate cuBLAS GEMM.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include "cutlass/cutlass.h"
#include "cute/tensor.hpp"
#include "cutlass/detail/sm100_blockscaled_layout.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/epilogue/fusion/operations.hpp"
#include "cutlass/epilogue/thread/activation.h"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"

#include <string>

using namespace cute;

namespace {

using ElementA = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using ElementB = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using ElementC = cutlass::bfloat16_t;
using ElementD = cutlass::bfloat16_t;
using ElementAccumulator = float;
using LayoutATag = cutlass::layout::RowMajor;
using LayoutBTag = cutlass::layout::ColumnMajor;
using LayoutCTag = cutlass::layout::RowMajor;
using LayoutDTag = cutlass::layout::RowMajor;
constexpr int AlignmentA = 32;
constexpr int AlignmentB = 32;
constexpr int AlignmentC = 128 / cutlass::sizeof_bits<ElementC>::value;
constexpr int AlignmentD = 128 / cutlass::sizeof_bits<ElementD>::value;
using ArchTag = cutlass::arch::Sm100;
using OperatorClass = cutlass::arch::OpClassBlockScaledTensorOp;

using SvdqFusion = cutlass::epilogue::fusion::PerColLinCombPerColBiasEltAct<
  cutlass::epilogue::thread::Identity, ElementD, float, ElementD, ElementC, float>;

template <class MmaTileShape, class ClusterShape, bool kSvdq>
struct NvFp4Gemm {
  using Fusion = std::conditional_t<kSvdq, SvdqFusion,
                                    cutlass::epilogue::fusion::LinearCombination<
                                      ElementD, float, ElementC, float>>;
  using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    ArchTag, OperatorClass, MmaTileShape, ClusterShape,
    cutlass::epilogue::collective::EpilogueTileAuto, ElementAccumulator, ElementAccumulator,
    ElementC, LayoutCTag, AlignmentC, ElementD, LayoutDTag, AlignmentD,
    cutlass::epilogue::collective::EpilogueScheduleAuto, Fusion>::CollectiveOp;
  using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    ArchTag, OperatorClass, ElementA, LayoutATag, AlignmentA, ElementB, LayoutBTag, AlignmentB,
    ElementAccumulator, MmaTileShape, ClusterShape,
    cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
      sizeof(typename CollectiveEpilogue::SharedStorage))>,
    cutlass::gemm::collective::KernelScheduleAuto>::CollectiveOp;
  using GemmKernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>,
                                                          CollectiveMainloop, CollectiveEpilogue,
                                                          void>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

  static void run(const void* a, const void* sfa, const void* b, const void* sfb, const void* c,
                  void* d, const float* alpha_vec, const void* bias, float alpha, float beta,
                  int m, int n, int k, int swizzle, torch::Tensor& workspace_holder,
                  cudaStream_t stream) {
    using StrideA = typename Gemm::GemmKernel::StrideA;
    using StrideB = typename Gemm::GemmKernel::StrideB;
    using StrideC = typename Gemm::GemmKernel::StrideC;
    using StrideD = typename Gemm::GemmKernel::StrideD;
    using Cfg = typename Gemm::GemmKernel::CollectiveMainloop::Sm1xxBlkScaledConfig;
    auto stride_a = cutlass::make_cute_packed_stride(StrideA{}, {m, k, 1});
    auto stride_b = cutlass::make_cute_packed_stride(StrideB{}, {n, k, 1});
    auto stride_c = cutlass::make_cute_packed_stride(StrideC{}, {m, n, 1});
    auto stride_d = cutlass::make_cute_packed_stride(StrideD{}, {m, n, 1});
    auto layout_sfa = Cfg::tile_atom_to_shape_SFA(cute::make_shape(m, n, k, 1));
    auto layout_sfb = Cfg::tile_atom_to_shape_SFB(cute::make_shape(m, n, k, 1));
    typename Gemm::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGemm,
      {m, n, k, 1},
      {static_cast<typename ElementA::DataType const*>(a), stride_a,
       static_cast<typename ElementB::DataType const*>(b), stride_b,
       static_cast<typename ElementA::ScaleFactorType const*>(sfa), layout_sfa,
       static_cast<typename ElementB::ScaleFactorType const*>(sfb), layout_sfb},
      {{}, static_cast<ElementC const*>(c), stride_c, static_cast<ElementD*>(d), stride_d}};
    if constexpr (kSvdq) {
      auto& fusion = args.epilogue.thread;
      fusion.alpha = alpha;
      fusion.beta = beta;
      fusion.alpha_ptr = alpha_vec;
      fusion.bias_ptr = static_cast<ElementD const*>(bias);
    } else {
      args.epilogue.thread.alpha = alpha;
      args.epilogue.thread.beta = beta;
    }
    args.scheduler.max_swizzle_size = swizzle;
    Gemm gemm;
    TORCH_CHECK(gemm.can_implement(args) == cutlass::Status::kSuccess,
                "CUTLASS NVFP4 GEMM cannot implement this problem");
    size_t ws = Gemm::get_workspace_size(args);
    if (workspace_holder.numel() < static_cast<int64_t>(ws)) {
      workspace_holder = torch::empty({static_cast<int64_t>(ws) + 1},
                                      torch::dtype(torch::kUInt8).device(torch::kCUDA));
    }
    TORCH_CHECK(gemm.initialize(args, workspace_holder.data_ptr(), stream) ==
                  cutlass::Status::kSuccess,
                "CUTLASS NVFP4 GEMM initialize failed");
    TORCH_CHECK(gemm.run(stream) == cutlass::Status::kSuccess, "CUTLASS NVFP4 GEMM run failed");
  }
};

torch::Tensor g_workspace = torch::Tensor();

// Variants: (tile, cluster). 2SM tiles use a 2x1 cluster (cta_group::2 UMMA).
using Tile0 = Shape<_256, _256, _256>;
using Tile1 = Shape<_256, _192, _256>;
using Tile2 = Shape<_256, _128, _256>;
using Tile3 = Shape<_128, _256, _256>;
using Cluster2SM = Shape<_2, _1, _1>;
using Cluster1SM = Shape<_1, _1, _1>;

int num_variants() { return 4; }

std::string variant_name(int idx) {
  static const char* kNames[] = {"256x256x256_2sm", "256x192x256_2sm", "256x128x256_2sm",
                                 "128x256x256_1sm"};
  return (idx >= 0 && idx < 4) ? kNames[idx] : "?";
}

template <class Tile, class Cluster>
void run_variant(bool svdq, const void* a, const void* sfa, const void* b, const void* sfb,
                 const void* c, void* d, const float* av, const void* bp, float alpha, float beta,
                 int m, int n, int k, int swizzle, cudaStream_t stream) {
  if (svdq) {
    NvFp4Gemm<Tile, Cluster, true>::run(a, sfa, b, sfb, c, d, av, bp, alpha, beta, m, n, k,
                                        swizzle, g_workspace, stream);
  } else {
    NvFp4Gemm<Tile, Cluster, false>::run(a, sfa, b, sfb, c, d, av, bp, alpha, beta, m, n, k,
                                         swizzle, g_workspace, stream);
  }
}

void gemm_entry(int variant, bool svdq, torch::Tensor a, torch::Tensor sfa, torch::Tensor b,
          torch::Tensor sfb, torch::Tensor d, c10::optional<torch::Tensor> c,
          c10::optional<torch::Tensor> alpha_vec, c10::optional<torch::Tensor> bias, float alpha,
          float beta, int swizzle) {
  const at::cuda::CUDAGuard guard(a.device());
  const int m = a.size(0), k = a.size(1) * 2, n = b.size(0);
  TORCH_CHECK(d.size(0) == m && d.size(1) == n && d.scalar_type() == torch::kBFloat16);
  if (!g_workspace.defined()) {
    g_workspace = torch::empty({1}, torch::dtype(torch::kUInt8).device(torch::kCUDA));
  }
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const void* cp = c.has_value() ? c->data_ptr() : nullptr;
  const float* av = alpha_vec.has_value() ? alpha_vec->data_ptr<float>() : nullptr;
  const void* bp = bias.has_value() ? bias->data_ptr() : nullptr;
  switch (variant) {
    case 0:
      return run_variant<Tile0, Cluster2SM>(svdq, a.data_ptr(), sfa.data_ptr(), b.data_ptr(),
                                            sfb.data_ptr(), cp, d.data_ptr(), av, bp, alpha, beta,
                                            m, n, k, swizzle, stream);
    case 1:
      return run_variant<Tile1, Cluster2SM>(svdq, a.data_ptr(), sfa.data_ptr(), b.data_ptr(),
                                            sfb.data_ptr(), cp, d.data_ptr(), av, bp, alpha, beta,
                                            m, n, k, swizzle, stream);
    case 2:
      return run_variant<Tile2, Cluster2SM>(svdq, a.data_ptr(), sfa.data_ptr(), b.data_ptr(),
                                            sfb.data_ptr(), cp, d.data_ptr(), av, bp, alpha, beta,
                                            m, n, k, swizzle, stream);
    case 3:
      return run_variant<Tile3, Cluster1SM>(svdq, a.data_ptr(), sfa.data_ptr(), b.data_ptr(),
                                            sfb.data_ptr(), cp, d.data_ptr(), av, bp, alpha, beta,
                                            m, n, k, swizzle, stream);
    default:
      TORCH_CHECK(false, "unknown CUTLASS variant ", variant);
  }
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gemm", &gemm_entry, "CUTLASS SM100 NVFP4 block-scaled GEMM (sm_110a)", py::arg("variant"),
        py::arg("svdq"), py::arg("a"), py::arg("sfa"), py::arg("b"), py::arg("sfb"), py::arg("d"),
        py::arg("c") = py::none(), py::arg("alpha_vec") = py::none(), py::arg("bias") = py::none(),
        py::arg("alpha") = 1.0f, py::arg("beta") = 0.0f, py::arg("swizzle") = 1);
  m.def("num_variants", &num_variants);
  m.def("variant_name", &variant_name);
}
