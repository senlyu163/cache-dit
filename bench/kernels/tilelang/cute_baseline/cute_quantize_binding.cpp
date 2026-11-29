// Python binding of the project's hand-written CuTe NVFP4 activation producer
// (csrc/kernels/svdq/cute/fp4/quantize/*), built for Jetson Thor (sm_110a) as a benchmark baseline.
//
// The producer is written for SM120, but its device code only uses SM80-class mma.sync / cp.async /
// ldmatrix plus the cvt.e2m1x2 / e4m3x2 conversions that sm_110a also provides; the build script
// copies the sources and relaxes the `__CUDA_ARCH__ >= 1200` guard to `>= 1000` (no other change).
// The dispatch below mirrors the row-major (`lora_layout="row_major"`) branch of
// csrc/kernels/svdq/svdq.cpp::quantize_w4a4.
#include <torch/extension.h>

#include "torch.h"
#include "quantize.h"

namespace {

void cute_quantize(torch::Tensor input, torch::Tensor output, torch::Tensor ascales,
                   c10::optional<torch::Tensor> lora_down, c10::optional<torch::Tensor> lora_act,
                   torch::Tensor smooth, std::vector<double> lora_scales_d) {
  TorchOpContext ctx;
  std::vector<float> lora_scales(lora_scales_d.begin(), lora_scales_d.end());
  const int64_t rank = lora_down.has_value() ? lora_down->size(-1) : 0;
  const int64_t K = input.size(-1);
  const int64_t M = input.numel() / K;
  torch::Tensor scratch_t;
  if (lora_down.has_value()) {
    const bool use_small_fused = rank == 64 && M <= 512 && K <= 3072;
    const bool use_split_k = ::svdq::cute_kernels::is_specialized_rank(rank) &&
                             (rank != 32 || M <= 8192) && !use_small_fused;
    if (use_split_k) scratch_t = at::empty({M, rank}, input.options().dtype(at::kFloat));
  }
  ::Tensor scratch;
  if (scratch_t.defined()) scratch = from_torch(scratch_t);
  auto quantize = &::svdq::cute_kernels::quantize_uni;
  if (rank == 32 && K > 3072) {
    quantize = &::svdq::cute_kernels::quantize_r32;
  } else if (rank == 64) {
    quantize = &::svdq::cute_kernels::quantize_r64;
  } else if (rank == 128) {
    quantize = &::svdq::cute_kernels::quantize_r128;
  }
  quantize(from_torch(input), from_torch(output), from_torch(ascales),
           lora_down.has_value() ? from_torch(*lora_down) : ::Tensor{},
           lora_act.has_value() ? from_torch(*lora_act) : ::Tensor{}, from_torch(smooth),
           std::move(lora_scales), scratch, ::Tensor{}, false, ::svdq::GateAct::kSiLU, false);
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("quantize", &cute_quantize, "Project CuTe NVFP4 SVDQ producer (row-major D), sm_110a build");
}
