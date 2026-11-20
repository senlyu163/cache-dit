"""Inline CUDA/PTX helpers injected into the TileLang SVDQ kernels via ``T.import_source``.

TileLang (0.1.15) lowers tcgen05 ``kind::f16`` / ``kind::i8`` / ``kind::mxf8f6f4`` natively, but it
cannot emit the NVFP4 block-scaled MMA ``tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16``
(UE4M3 scales per 16 elements, K = 64 per instruction). These helpers issue that instruction, the
scale-factor ``tcgen05.cp`` copies and the BF16 LoRA MMAs through inline PTX while TileLang still owns
TMA, mbarriers, TMEM allocation, the persistent scheduler and the epilogue.

The structure follows FlashRT's Thor TileLang NVFP4 GEMM (Apache-2.0,
``flash_rt/hardware/thor/tilelang/nvfp4.py``), rewritten for the SVDQuant contract:

* every 64-K MMA consumes one CUTLASS ``Sm1xxBlkScaledConfig`` 128x4 512 B scale atom per 128 rows,
  copied with ``tcgen05.cp.32x128b.warpx4`` (the atom byte order *is* the warpx4 chunk order);
* A scales of MMA ``m`` live at TMEM columns ``sf0 + 4 m``, B scales at ``sf0 + 16 + 4 NB m + 4 i``
  (``NB`` = 128-row chunks of the B tile, ``i`` = chunk);
* the low-rank (LoRA-up) term is issued as ``kind::f16`` BF16 MMAs into the *same* FP32 TMEM
  accumulator, reusing the 128 B-row stage buffers (both operand kinds use K-major SWIZZLE_128B
  descriptors with SBO = 1024 B and a 32 B K step).

Quantization helpers reproduce the native/CuTe producer arithmetic bit for bit:
``x_s = bf16(__fdividef(x, smooth))``; NVFP4 ``scale = fminf(amax / 6, 448)``,
``rscale = rcp.approx.ftz(scale)``, ``cvt.rn.satfinite.e2m1x2`` codes and ``cvt.rn.satfinite.e4m3x2``
scales; INT4 ``scale = amax * (1/7)`` stored in the model dtype, ``cvt.rni`` + ``cvt.pack.sat.s4``.
"""

from __future__ import annotations


def nvfp4_instr_desc(m: int, n: int) -> int:
  """Instruction descriptor of ``kind::mxf4nvf4.block_scale.block16`` (E2M1 x E2M1, UE4M3 SF).

  Bit layout of CUTLASS ``UMMA::InstrDescriptorBlockScaled``: a/b format E2M1 (=1) at bits 7/10,
  K-major A/B, ``n_dim = N >> 3`` at bit 17, ``scale_format = 0`` (UE4M3) at bit 23,
  ``m_dim = M >> 4`` at bit 24, scale-factor ids 0, dense K = 64.
  """

  assert m == 128 and n % 8 == 0 and 8 <= n <= 256, (m, n)
  return (1 << 7) | (1 << 10) | ((n >> 3) << 17) | (0 << 23) | ((m >> 4) << 24)


def f16_instr_desc(m: int, n: int, dtype: str = "bfloat16") -> int:
  """Instruction descriptor of ``kind::f16`` (BF16/FP16 x BF16/FP16 -> FP32, both K-major).

  Same encoding as TileLang's ``GetTCGEN5InstrDesc``: ``c_format = 1`` (F32) at bit 4,
  a/b format (F16 = 0, BF16 = 1) at bits 7/10, ``n_dim`` at bit 17, ``m_dim`` at bit 24.
  """

  assert m in (64, 128) and n % 16 == 0 and 16 <= n <= 256, (m, n)
  fmt = {"bfloat16": 1, "float16": 0}[dtype]
  return (1 << 4) | (fmt << 7) | (fmt << 10) | ((n >> 3) << 17) | ((m >> 4) << 24)


MMA_HELPERS = r"""
#ifndef SVDQ_TL_MMA_HELPERS
#define SVDQ_TL_MMA_HELPERS
// One NVFP4 K stage (NMMA x K64) issued by one elected thread of the MMA warp:
//   NMMA A-side + NB * NMMA B-side scale-atom copies (smem -> TMEM, tcgen05.cp 32x128b.warpx4),
//   then NMMA tcgen05.mma kind::mxf4nvf4.block16 (M = 128, N = 128 * NB) into tmem_c + c_col.
// sfa: NMMA consecutive 512 B atoms (one per K64) of the 128-row A tile.
// sfb: NB chunks x NMMA atoms, chunk-major (row i * NMMA + m).
// a / b: 128 B-row K-major SWIZZLE_128B tiles of this stage (row = 256 e2m1 = 128 bytes).
template <int NB, int NMMA, bool COPY_SF = true>
__device__ __forceinline__ void svdq_tl_nvfp4_stage(const uint32_t* tmem_c, int c_col, const void* a,
                                                    const void* b, uint32_t idesc, const uint32_t* tmem_sf,
                                                    int sf_col, const void* sfa, const void* sfb, int acc0) {
  if (cute::elect_one_sync()) {
    const uint32_t sf0 = (*tmem_sf) + sf_col;
    char* pa = const_cast<char*>(static_cast<const char*>(sfa));
    char* pb = const_cast<char*>(static_cast<const char*>(sfb));
#pragma unroll
    for (int m = 0; m < NMMA; ++m) {
      if constexpr (!COPY_SF) break;
      asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;"
                   :: "r"(sf0 + m * 4), "l"(tl::make_sf_smem_desc(pa + m * 512)));
#pragma unroll
      for (int i = 0; i < NB; ++i)
        asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;"
                     :: "r"(sf0 + 16 + m * 4 * NB + i * 4),
                        "l"(tl::make_sf_smem_desc(pb + (i * NMMA + m) * 512)));
    }
    tl::Tcgen05SMemDescriptor da, db;
    tl::initialize_tcgen05_descriptor(da, a, 1, 64, 0, 0, 2);
    tl::initialize_tcgen05_descriptor(db, b, 1, 64, 0, 0, 2);
    const uint32_t d = (*tmem_c) + c_col;
#pragma unroll
    for (int m = 0; m < NMMA; ++m) {
      const uint64_t ad = uint64_t(da + m * 32);
      const uint64_t bd = uint64_t(db + m * 32);
      const uint32_t acc = (m == 0) ? uint32_t(acc0) : 1u;
      asm volatile(
          "{\n\t.reg .pred p;\n\t"
          "setp.ne.b32 p, %4, 0;\n\t"
          "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0], %1, %2, %3, [%5], [%6], p;\n\t}\n"
          :: "r"(d), "l"(ad), "l"(bd), "r"(idesc), "r"(acc), "r"(sf0 + m * 4), "r"(sf0 + 16 + m * 4 * NB));
    }
  }
}

// One 16-bit K stage (up to 4 x K16 = 64 BF16/FP16 per 128 B row): n_k16 tcgen05.mma kind::f16
// into tmem_c + c_col. Used for the fused LoRA-up term and for the dequantized INT4 operands.
__device__ __forceinline__ void svdq_tl_f16_stage(const uint32_t* tmem_c, int c_col, const void* a,
                                                  const void* b, uint32_t idesc, int n_k16, int acc0) {
  if (cute::elect_one_sync()) {
    tl::Tcgen05SMemDescriptor da, db;
    tl::initialize_tcgen05_descriptor(da, a, 1, 64, 0, 0, 2);
    tl::initialize_tcgen05_descriptor(db, b, 1, 64, 0, 0, 2);
    const uint32_t d = (*tmem_c) + c_col;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      if (m < n_k16) {
        const uint64_t ad = uint64_t(da + m * 32);
        const uint64_t bd = uint64_t(db + m * 32);
        const uint32_t acc = (m == 0) ? uint32_t(acc0) : 1u;
        asm volatile(
            "{\n\t.reg .pred p;\n\t"
            "setp.ne.b32 p, %4, 0;\n\t"
            "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n\t}\n"
            :: "r"(d), "l"(ad), "l"(bd), "r"(idesc), "r"(acc));
      }
    }
  }
}

// tcgen05.commit (cta_group::1) arriving on the mbarrier at the same smem offset in every CTA of
// `mask` (2-CTA TMA-multicast clusters: a stage is refilled only after both CTAs consumed it).
__device__ __forceinline__ void svdq_tl_commit_mc(void* bar, int mask) {
  const unsigned int addr = static_cast<unsigned int>(__cvta_generic_to_shared(bar));
  const unsigned short m = static_cast<unsigned short>(mask);
  if (cute::elect_one_sync()) {
    asm volatile(
        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;"
        :: "r"(addr), "h"(m) : "memory");
  }
}
#endif
"""

QUANT_HELPERS = r"""
#ifndef SVDQ_TL_QUANT_HELPERS
#define SVDQ_TL_QUANT_HELPERS
#include <cuda_bf16.h>
#include <cuda_fp16.h>

__device__ __forceinline__ float svdq_tl_rcp_approx(float x) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
// Two fp32 values -> one byte of e2m1 codes (lo in the low nibble), RN-even, saturating.
__device__ __forceinline__ uint32_t svdq_tl_e2m1x2(float lo, float hi) {
  uint32_t r;
  asm volatile("{ .reg .b8 tmp; cvt.rn.satfinite.e2m1x2.f32 tmp, %1, %2; cvt.u32.u8 %0, tmp; }"
               : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
// fp32 -> ue4m3 byte (RN-even, saturating), the producer's cvt.rn.satfinite.e4m3x2 on one lane.
__device__ __forceinline__ uint32_t svdq_tl_e4m3(float x) {
  uint16_t r;
  asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(0.0f), "f"(x));
  return uint32_t(r) & 0xFFu;
}
// Smoothed value of the native/CuTe producers: bf16(__fdividef(x, s)) (or fp16 for FP16 inputs).
__device__ __forceinline__ float svdq_tl_smooth_bf16(float x, float s) {
  return __bfloat162float(__float2bfloat16_rn(__fdividef(x, s)));
}
__device__ __forceinline__ float svdq_tl_smooth_f16(float x, float s) {
  return __half2float(__float2half_rn(__fdividef(x, s)));
}
// NVFP4 block (16 smoothed fp32 values) -> 8 code bytes (2 words) + ue4m3 scale byte.
// scale = fminf(amax / 6, 448); rscale = rcp.approx.ftz(scale) from the fp32 (not fp8) scale.
__device__ __forceinline__ uint32_t svdq_tl_nvfp4_block16(const float* v, uint32_t* w) {
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(v[i]));
  const float scale = fminf(amax / 6.0f, 448.0f);
  const float rscale = svdq_tl_rcp_approx(scale);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    uint32_t u = 0;
#pragma unroll
    for (int p = 0; p < 4; ++p)
      u |= svdq_tl_e2m1x2(v[8 * h + 2 * p] * rscale, v[8 * h + 2 * p + 1] * rscale) << (8 * p);
    w[h] = u;
  }
  return svdq_tl_e4m3(scale);
}
// INT4 group helpers: scale = amax * (1/7) (signed) or (1/15) (unsigned), codes cvt.rni + sat pack.
__device__ __forceinline__ uint32_t svdq_tl_s4x8(const float* v, float rscale) {
  uint32_t r = 0;
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    int a, b;
    uint32_t q;
    asm volatile("cvt.rni.s32.f32 %0, %1;" : "=r"(a) : "f"(v[2 * p] * rscale));
    asm volatile("cvt.rni.s32.f32 %0, %1;" : "=r"(b) : "f"(v[2 * p + 1] * rscale));
    asm volatile("cvt.pack.sat.s4.s32.b32 %0, %1, %2, 0;" : "=r"(q) : "r"(b), "r"(a));
    r |= (q & 0xFFu) << (8 * p);
  }
  return r;
}
__device__ __forceinline__ uint32_t svdq_tl_u4x8(const float* v, float rscale) {
  uint32_t r = 0;
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    int a, b;
    uint32_t q;
    asm volatile("cvt.rni.s32.f32 %0, %1;" : "=r"(a) : "f"(v[2 * p] * rscale));
    asm volatile("cvt.rni.s32.f32 %0, %1;" : "=r"(b) : "f"(v[2 * p + 1] * rscale));
    asm volatile("cvt.pack.sat.u4.s32.b32 %0, %1, %2, 0;" : "=r"(q) : "r"(b), "r"(a));
    r |= (q & 0xFFu) << (8 * p);
  }
  return r;
}
#endif
"""

ROW_QUANT_HELPERS = r"""
#ifndef SVDQ_TL_ROW_QUANT_HELPERS
#define SVDQ_TL_ROW_QUANT_HELPERS
// Half-row loaders. A K-major SWIZZLE_128B smem stage tile has 128 B rows (64 x 16-bit values,
// 1024 B aligned base): 16 B chunk j of row r lives at r * 128 + ((j ^ (r & 7)) << 4). Thread pair
// (2r, 2r + 1) owns row r; half h covers values [32 h, 32 h + 32) = chunks 4h .. 4h + 3.
template <bool BF16>
__device__ __forceinline__ void svdq_tl_load_half32(const void* tile, int r, int h, float* v) {
  const char* base = static_cast<const char*>(tile) + r * 128;
#pragma unroll
  for (int jj = 0; jj < 4; ++jj) {
    const int j = 4 * h + jj;
    const uint4 q = *reinterpret_cast<const uint4*>(base + ((j ^ (r & 7)) << 4));
    const uint32_t w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 f;
      if constexpr (BF16) {
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[i]));
      } else {
        f = __half22float2(*reinterpret_cast<const __half2*>(&w[i]));
      }
      v[8 * jj + 2 * i] = f.x;
      v[8 * jj + 2 * i + 1] = f.y;
    }
  }
}
// Smoothing of the producers, x_s = dtype(__fdividef(x, s)). div.approx.f32 is defined as
// a * rcp.approx(b), so with rs = rcp.approx.ftz(s) precomputed per column (staged in smem) this is
// bit-identical while costing one FMUL instead of a MUFU per element.
template <bool BF16>
__device__ __forceinline__ void svdq_tl_smooth_half32(float* v, const float* rs) {
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    const float t = v[i] * rs[i];
    v[i] = BF16 ? __bfloat162float(__float2bfloat16_rn(t)) : __half2float(__float2half_rn(t));
  }
}
// NVFP4 half row: 2 blocks of 16 -> 16 code bytes (one 16 B store) + 2 scale bytes; the pair
// combines its scale bytes with one shuffle and thread h == 0 stores the row's 4-byte SF word.
template <bool SMOOTH>
__device__ __forceinline__ void svdq_tl_nvfp4_half32(const void* tile, const void* rs_tile, int r,
                                                     void* q_row, void* sf_word, int store) {
  const int h = threadIdx.x & 1;
  float v[32];
  svdq_tl_load_half32<true>(tile, r, h, v);
  if constexpr (SMOOTH) svdq_tl_smooth_half32<true>(v, static_cast<const float*>(rs_tile) + 32 * h);
  uint32_t w[4];
  uint32_t sfw = svdq_tl_nvfp4_block16(v, w) | (svdq_tl_nvfp4_block16(v + 16, w + 2) << 8);
  sfw <<= 16 * h;
  sfw |= __shfl_xor_sync(0xffffffffu, sfw, 1);
  if (store) *reinterpret_cast<uint4*>(static_cast<char*>(q_row) + 16 * h) = make_uint4(w[0], w[1], w[2], w[3]);
  if (h == 0) *static_cast<uint32_t*>(sf_word) = store ? sfw : 0u;
}
// INT4 half row of one 64-value group: the pair combines amax with one shuffle; scale =
// amax * (1/7) (signed) or (1/15) (unsigned) in fp32, stored in the model dtype by thread h == 0;
// rscale = rcp.approx.ftz(fp32 scale); codes via cvt.rni + cvt.pack.sat.{s4,u4}.
template <bool BF16, bool SMOOTH, bool UNSIGNED>
__device__ __forceinline__ void svdq_tl_int4_half32(const void* tile, const void* rs_tile, int r,
                                                    void* q_row, void* scale_out, int store) {
  const int h = threadIdx.x & 1;
  float v[32];
  svdq_tl_load_half32<BF16>(tile, r, h, v);
  if constexpr (SMOOTH) svdq_tl_smooth_half32<BF16>(v, static_cast<const float*>(rs_tile) + 32 * h);
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(v[i]));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
  constexpr float kRcpQmax = UNSIGNED ? (1.0f / 15.0f) : (1.0f / 7.0f);
  const float scale = amax * kRcpQmax;
  const float rscale = svdq_tl_rcp_approx(scale);
  uint32_t w[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) w[j] = UNSIGNED ? svdq_tl_u4x8(v + 8 * j, rscale) : svdq_tl_s4x8(v + 8 * j, rscale);
  if (store) {
    *reinterpret_cast<uint4*>(static_cast<char*>(q_row) + 16 * h) = make_uint4(w[0], w[1], w[2], w[3]);
    if (h == 0) {
      if constexpr (BF16) {
        *static_cast<__nv_bfloat16*>(scale_out) = __float2bfloat16_rn(scale);
      } else {
        *static_cast<__half*>(scale_out) = __float2half_rn(scale);
      }
    }
  }
}
// Staged-output variants (full-line TMA stores instead of scattered 16 B / 4 B global stores).
// Codes of row r go to a 128 B-row SWIZZLE_128B staging tile: logical 16 B chunk c of row r lives
// at r * 128 + ((c ^ (r & 7)) << 4); chunk c = 2 * sub + h for 32 code bytes per 64-column block.
// NVFP4 scale words go to a [blocks][128] u32 atom staging tile (one 512 B atom per 64 K block),
// INT4 scales to a [blocks][128] 16-bit tile (one 256 B row of the [K/64, M] scale matrix per block).
template <bool SMOOTH>
__device__ __forceinline__ void svdq_tl_nvfp4_half32_st(const void* tile, const void* rs_tile, int r,
                                                        void* q_stage, int chunk_pair, void* sf_slot) {
  const int h = threadIdx.x & 1;
  float v[32];
  svdq_tl_load_half32<true>(tile, r, h, v);
  if constexpr (SMOOTH) svdq_tl_smooth_half32<true>(v, static_cast<const float*>(rs_tile) + 32 * h);
  uint32_t w[4];
  uint32_t sfw = svdq_tl_nvfp4_block16(v, w) | (svdq_tl_nvfp4_block16(v + 16, w + 2) << 8);
  sfw <<= 16 * h;
  sfw |= __shfl_xor_sync(0xffffffffu, sfw, 1);
  const int c = 2 * chunk_pair + h;
  *reinterpret_cast<uint4*>(static_cast<char*>(q_stage) + r * 128 + ((c ^ (r & 7)) << 4)) =
      make_uint4(w[0], w[1], w[2], w[3]);
  if (h == 0) *static_cast<uint32_t*>(sf_slot) = sfw;
}
template <bool BF16, bool SMOOTH, bool UNSIGNED>
__device__ __forceinline__ void svdq_tl_int4_half32_st(const void* tile, const void* rs_tile, int r,
                                                       void* q_stage, int chunk_pair, void* scale_slot) {
  const int h = threadIdx.x & 1;
  float v[32];
  svdq_tl_load_half32<BF16>(tile, r, h, v);
  if constexpr (SMOOTH) svdq_tl_smooth_half32<BF16>(v, static_cast<const float*>(rs_tile) + 32 * h);
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(v[i]));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
  constexpr float kRcpQmax = UNSIGNED ? (1.0f / 15.0f) : (1.0f / 7.0f);
  const float scale = amax * kRcpQmax;
  const float rscale = svdq_tl_rcp_approx(scale);
  uint32_t w[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) w[j] = UNSIGNED ? svdq_tl_u4x8(v + 8 * j, rscale) : svdq_tl_s4x8(v + 8 * j, rscale);
  const int c = 2 * chunk_pair + h;
  *reinterpret_cast<uint4*>(static_cast<char*>(q_stage) + r * 128 + ((c ^ (r & 7)) << 4)) =
      make_uint4(w[0], w[1], w[2], w[3]);
  if (h == 0) {
    if constexpr (BF16) {
      *static_cast<__nv_bfloat16*>(scale_slot) = __float2bfloat16_rn(scale);
    } else {
      *static_cast<__half*>(scale_slot) = __float2half_rn(scale);
    }
  }
}
// Quarter-row variants: thread quad (4r .. 4r + 3) owns row r; part p covers values [16p, 16p+16)
// = chunks 2p, 2p + 1 (one NVFP4 block per thread; a quarter of an INT4 group).
template <bool BF16>
__device__ __forceinline__ void svdq_tl_load_q16(const void* tile, int r, int p, float* v) {
  const char* base = static_cast<const char*>(tile) + r * 128;
#pragma unroll
  for (int jj = 0; jj < 2; ++jj) {
    const int j = 2 * p + jj;
    const uint4 q = *reinterpret_cast<const uint4*>(base + ((j ^ (r & 7)) << 4));
    const uint32_t w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 f;
      if constexpr (BF16) {
        f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[i]));
      } else {
        f = __half22float2(*reinterpret_cast<const __half2*>(&w[i]));
      }
      v[8 * jj + 2 * i] = f.x;
      v[8 * jj + 2 * i + 1] = f.y;
    }
  }
}
template <bool BF16>
__device__ __forceinline__ void svdq_tl_smooth_q16(float* v, const float* rs) {
  const float4* r4 = reinterpret_cast<const float4*>(rs);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float4 f = r4[i];
    const float m[4] = {f.x, f.y, f.z, f.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float t = v[4 * i + j] * m[j];
      v[4 * i + j] = BF16 ? __bfloat162float(__float2bfloat16_rn(t)) : __half2float(__float2half_rn(t));
    }
  }
}
template <bool SMOOTH>
__device__ __forceinline__ void svdq_tl_nvfp4_q16(const void* tile, const void* rs_tile, int r,
                                                  void* q_row, void* sf_word, int store) {
  const int p = threadIdx.x & 3;
  float v[16];
  svdq_tl_load_q16<true>(tile, r, p, v);
  if constexpr (SMOOTH) svdq_tl_smooth_q16<true>(v, static_cast<const float*>(rs_tile) + 16 * p);
  uint32_t w[2];
  uint32_t sfw = svdq_tl_nvfp4_block16(v, w) << (8 * p);
  sfw |= __shfl_xor_sync(0xffffffffu, sfw, 1);
  sfw |= __shfl_xor_sync(0xffffffffu, sfw, 2);
  if (store) *reinterpret_cast<uint2*>(static_cast<char*>(q_row) + 8 * p) = make_uint2(w[0], w[1]);
  if (p == 0) *static_cast<uint32_t*>(sf_word) = store ? sfw : 0u;
}
template <bool BF16, bool SMOOTH, bool UNSIGNED>
__device__ __forceinline__ void svdq_tl_int4_q16(const void* tile, const void* rs_tile, int r,
                                                 void* q_row, void* scale_out, int store) {
  const int p = threadIdx.x & 3;
  float v[16];
  svdq_tl_load_q16<BF16>(tile, r, p, v);
  if constexpr (SMOOTH) svdq_tl_smooth_q16<BF16>(v, static_cast<const float*>(rs_tile) + 16 * p);
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(v[i]));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
  constexpr float kRcpQmax = UNSIGNED ? (1.0f / 15.0f) : (1.0f / 7.0f);
  const float scale = amax * kRcpQmax;
  const float rscale = svdq_tl_rcp_approx(scale);
  const uint32_t w0 = UNSIGNED ? svdq_tl_u4x8(v, rscale) : svdq_tl_s4x8(v, rscale);
  const uint32_t w1 = UNSIGNED ? svdq_tl_u4x8(v + 8, rscale) : svdq_tl_s4x8(v + 8, rscale);
  if (store) {
    *reinterpret_cast<uint2*>(static_cast<char*>(q_row) + 8 * p) = make_uint2(w0, w1);
    if (p == 0) {
      if constexpr (BF16) {
        *static_cast<__nv_bfloat16*>(scale_out) = __float2bfloat16_rn(scale);
      } else {
        *static_cast<__half*>(scale_out) = __float2half_rn(scale);
      }
    }
  }
}
// rs[i] = rcp.approx.ftz(smooth[i]) for the smoothing above (one thread per element).
template <bool BF16>
__device__ __forceinline__ float svdq_tl_rcp_smooth(const void* smooth, int i) {
  const float s = BF16 ? __bfloat162float(static_cast<const __nv_bfloat16*>(smooth)[i])
                       : __half2float(static_cast<const __half*>(smooth)[i]);
  return svdq_tl_rcp_approx(s);
}
#endif
"""

DEQUANT_HELPERS = r"""
#ifndef SVDQ_TL_DEQUANT_HELPERS
#define SVDQ_TL_DEQUANT_HELPERS
#include <cuda_bf16.h>
#include <cuda_fp16.h>
// INT4 -> 16-bit operand dequantization for the tcgen05 kind::f16 INT4 GEMM.
// Input: 128 B-row SWIZZLE_128B TMA stage tile of two's-complement nibbles (256 K per row); group g
// (64 K) occupies 16 B chunks 2g, 2g + 1. Output: 128 B-row SWIZZLE_128B 16-bit tile (one group =
// 64 values per row), the canonical K-major UMMA layout. Thread half h converts input chunk 2g + h
// (32 values) into output chunks 4h .. 4h + 3.
// Exact conversion: u = v ^ 8 (biased nibble), (u | 0x6400) - 0x6408 = q in fp16 (0x4300 / 0x4308 in
// bf16), then one rounding of q * scale. Inside every 8-value word the values come out in the order
// [0, 4, 1, 5, 2, 6, 3, 7]; A and W use the same permutation, so the K reduction is unchanged.
template <bool BF16, bool SIGNED = true>
__device__ __forceinline__ uint32_t svdq_tl_dq_pair(uint32_t x, int j, uint32_t s2) {
  const uint32_t t = ((x >> (4 * j)) & 0x000F000Fu) | (BF16 ? 0x43004300u : 0x64006400u);
  constexpr float kBf = SIGNED ? 136.0f : 128.0f;
  constexpr float kHf = SIGNED ? 1032.0f : 1024.0f;
  uint32_t r;
  if constexpr (BF16) {
    const __nv_bfloat162 v = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&t),
                                     __floats2bfloat162_rn(kBf, kBf));
    const __nv_bfloat162 o = __hmul2(v, *reinterpret_cast<const __nv_bfloat162*>(&s2));
    r = *reinterpret_cast<const uint32_t*>(&o);
  } else {
    const __half2 v = __hsub2(*reinterpret_cast<const __half2*>(&t), __floats2half2_rn(kHf, kHf));
    const __half2 o = __hmul2(v, *reinterpret_cast<const __half2*>(&s2));
    r = *reinterpret_cast<const uint32_t*>(&o);
  }
  return r;
}
template <bool BF16, bool SIGNED = true>
__device__ __forceinline__ void svdq_tl_dq_int4_row(const void* stage_tile, int r, int g,
                                                    const void* scale_ptr, void* out_tile) {
  const int h = threadIdx.x & 1;
  const char* in = static_cast<const char*>(stage_tile) + r * 128;
  const uint4 q = *reinterpret_cast<const uint4*>(in + (((2 * g + h) ^ (r & 7)) << 4));
  const uint16_t s = *static_cast<const uint16_t*>(scale_ptr);
  const uint32_t s2 = uint32_t(s) | (uint32_t(s) << 16);
  constexpr uint32_t kFlip = SIGNED ? 0x88888888u : 0u;
  const uint32_t words[4] = {q.x ^ kFlip, q.y ^ kFlip, q.z ^ kFlip, q.w ^ kFlip};
  char* out = static_cast<char*>(out_tile) + r * 128;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    uint4 o;
    o.x = svdq_tl_dq_pair<BF16, SIGNED>(words[i], 0, s2);
    o.y = svdq_tl_dq_pair<BF16, SIGNED>(words[i], 1, s2);
    o.z = svdq_tl_dq_pair<BF16, SIGNED>(words[i], 2, s2);
    o.w = svdq_tl_dq_pair<BF16, SIGNED>(words[i], 3, s2);
    *reinterpret_cast<uint4*>(out + (((4 * h + i) ^ (r & 7)) << 4)) = o;
  }
}
// mbarrier helpers for hand-written pipelines inside one opaque call (TileLang inserts full
// thread-storage syncs around every opaque call that touches shared memory, so the whole per-stage
// dequant loop lives in C++ and is ordered by these mbarriers instead).
__device__ __forceinline__ void svdq_tl_mbar_wait(void* bar, uint32_t parity) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
  asm volatile(
      "{\n\t.reg .pred P1;\n\tLAB_WAIT:\n\t"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n\t"
      "@P1 bra DONE;\n\tbra LAB_WAIT;\n\tDONE:\n\t}\n" :: "r"(addr), "r"(parity) : "memory");
}
__device__ __forceinline__ void svdq_tl_mbar_arrive(void* bar) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(addr) : "memory");
}
// One INT4 TMA stage (up to 4 groups of 64 K) for the dequantizer warps, as a single opaque call
// (TileLang would otherwise wrap every helper call that touches shared memory in CTA-wide syncs).
//   Threads [0, 2 BM) convert A rows (a pair per row), [2 BM, 2 (BM + BN)) convert W rows.
//   Per group: wait deq_empty[d] (MMA released buffer d), convert into buffer d,
//   fence.proxy.async (generic-proxy smem writes -> tensor-core reads), __syncwarp, lane 0 arrives
//   on deq_full[d] (barrier count = number of dequantizer warps). bar = 8-byte mbarrier array.
template <bool BF16, bool A_SIGNED, int BM, int BN>
__device__ __forceinline__ void svdq_tl_dq_int4_stage(int t, int ngroups, int gc0,
                                                      const void* a_stage, const void* w_stage,
                                                      const void* as_stage, const void* ws_stage,
                                                      void* a_d, void* w_d, void* deq_full,
                                                      void* deq_empty) {
  constexpr int kADq = 2 * BM;
  const bool is_w = t >= kADq;
  const int r = is_w ? (t - kADq) / 2 : t / 2;
  const int lane = threadIdx.x & 31;
  const char* src = static_cast<const char*>(is_w ? w_stage : a_stage);
  const uint16_t* sc = static_cast<const uint16_t*>(is_w ? ws_stage : as_stage);
  const int sc_stride = is_w ? BN : BM;
  const int tile_bytes = is_w ? BN * 128 : BM * 128;
  char* dst0 = static_cast<char*>(is_w ? w_d : a_d);
  uint64_t* full = static_cast<uint64_t*>(deq_full);
  uint64_t* empty = static_cast<uint64_t*>(deq_empty);
#pragma unroll 1
  for (int g = 0; g < ngroups; ++g) {
    const int gc = gc0 + g;
    const int d = gc & 1;
    svdq_tl_mbar_wait(empty + d, ((gc >> 1) & 1) ^ 1);
    char* dst = dst0 + d * tile_bytes;
    const void* sp = sc + g * sc_stride + r;
    if (is_w) {
      svdq_tl_dq_int4_row<BF16, true>(src, r, g, sp, dst);
    } else {
      svdq_tl_dq_int4_row<BF16, A_SIGNED>(src, r, g, sp, dst);
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncwarp();
    if (lane == 0) svdq_tl_mbar_arrive(full + d);
  }
}
// One arrival per warp on an mbarrier whose count is the number of arriving warps.
__device__ __forceinline__ void svdq_tl_warp_arrive(void* bar) {
  __syncwarp();
  if ((threadIdx.x & 31) == 0) svdq_tl_mbar_arrive(bar);
}
__device__ __forceinline__ void svdq_tl_fence_async_smem() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
#endif
"""
