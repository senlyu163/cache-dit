"""Inline CUDA/PTX helpers injected into the TileLang SVDQ NVFP4 kernels via ``T.import_source``.

TileLang lowers tcgen05 ``kind::f16`` / ``kind::mxf8f6f4`` natively, but it cannot emit the NVFP4
block-scaled MMA ``tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16`` (E2M1 operands,
UE4M3 scales per 16 elements, K = 64 per instruction). These helpers issue that instruction, the
scale-factor ``tcgen05.cp`` copies, the BF16 LoRA MMAs and the epilogue's TMEM -> global path
through inline PTX, while TileLang owns TMA, mbarriers, TMEM allocation, warp roles and scheduling.

GEMM conventions:

* every 64-K MMA consumes one CUTLASS ``Sm1xxBlkScaledConfig`` 128x4 (512 B) scale atom per 128
  rows, copied with ``tcgen05.cp.32x128b.warpx4`` (the atom byte order *is* the warpx4 chunk order);
* one TMEM scale-factor region per CTA (``sf0``): A scales of MMA ``m`` at ``sf0 + 4 m``, B scales
  at ``sf0 + 16 + 4 NB m + 4 i`` (``NB`` = 128-row chunks of the B tile, ``i`` = chunk). The region
  is rewritten every stage: ``tcgen05.cp`` and ``tcgen05.mma`` issued by one thread execute in
  issue order (the CUTLASS SM100 block-scaled mainloop relies on the same guarantee);
* the low-rank (LoRA-up) term is issued as ``kind::f16`` BF16 MMAs into the *same* FP32 TMEM
  accumulator, reusing the 128 B-row stage buffers (both operand kinds use K-major SWIZZLE_128B
  descriptors with SBO = 1024 B and a 32 B K step).

Quantization helpers reproduce the native/CuTe producer arithmetic bit for bit:
``x_s = bf16(__fdividef(x, smooth))``, ``scale = fminf(amax / 6, 448)``,
``rscale = rcp.approx.ftz(scale)``, ``cvt.rn.satfinite.e2m1x2`` codes and
``cvt.rn.satfinite.e4m3x2`` scales.
"""

from __future__ import annotations


def nvfp4_instr_desc(m: int, n: int) -> int:
  """Instruction descriptor of ``kind::mxf4nvf4.block_scale.block16`` (E2M1 x E2M1, UE4M3 SF).

  Bit layout of CUTLASS ``UMMA::InstrDescriptorBlockScaled``: a/b format E2M1 (=1) at bits 7/10,
  K-major A/B, ``n_dim = N >> 3`` at bit 17, ``scale_format = 0`` (UE4M3) at bit 23,
  ``m_dim = M >> 4`` at bit 24, scale-factor ids 0, dense K = 64.
  """

  assert m in (128, 256) and n % 8 == 0 and 8 <= n <= 256, (m, n)  # 256: cta_group::2
  return (1 << 7) | (1 << 10) | ((n >> 3) << 17) | (0 << 23) | ((m >> 4) << 24)


def f16_instr_desc(m: int, n: int, dtype: str = "bfloat16") -> int:
  """Instruction descriptor of ``kind::f16`` (BF16/FP16 x BF16/FP16 -> FP32, both K-major).

  Same encoding as TileLang's ``GetTCGEN5InstrDesc``: ``c_format = 1`` (F32) at bit 4,
  a/b format (F16 = 0, BF16 = 1) at bits 7/10, ``n_dim`` at bit 17, ``m_dim`` at bit 24.
  """

  assert m in (64, 128, 256) and n % 16 == 0 and 16 <= n <= 256, (m, n)  # 256: cta_group::2
  fmt = {"bfloat16": 1, "float16": 0}[dtype]
  return (1 << 4) | (fmt << 7) | (fmt << 10) | ((n >> 3) << 17) | ((m >> 4) << 24)


MMA_HELPERS = r"""
#ifndef SVDQ_TL_MMA_HELPERS
#define SVDQ_TL_MMA_HELPERS
#include <cuda_bf16.h>
// One NVFP4 K stage (NMMA x K64) issued by one elected thread of the MMA warp:
//   NMMA A-side + NB * NMMA B-side scale-atom copies (smem -> TMEM, tcgen05.cp 32x128b.warpx4),
//   then NMMA tcgen05.mma kind::mxf4nvf4.block16 (M = 128, N = 128 * NB) into tmem_c + c_col.
// sfa: NMMA consecutive 512 B atoms (one per K64) of the 128-row A tile.
// sfb: NB chunks x NMMA atoms, chunk-major (row i * NMMA + m).
// a / b: 128 B-row K-major SWIZZLE_128B tiles of this stage (row = 256 e2m1 = 128 bytes).
template <int NB, int NMMA, bool COPY_SF = true>
__device__ __forceinline__ void svdq_tl_nvfp4_stage(const uint32_t* tmem, int c_col, const void* a,
                                                    const void* b, uint32_t idesc, int sf_col,
                                                    const void* sfa, const void* sfb, int acc0) {
  if (cute::elect_one_sync()) {
    const uint32_t sf0 = (*tmem) + sf_col;
    char* pa = const_cast<char*>(static_cast<const char*>(sfa));
    char* pb = const_cast<char*>(static_cast<const char*>(sfb));
    if constexpr (COPY_SF) {
#pragma unroll
      for (int m = 0; m < NMMA; ++m) {
        asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;"
                     :: "r"(sf0 + m * 4), "l"(tl::make_sf_smem_desc(pa + m * 512)));
#pragma unroll
        for (int i = 0; i < NB; ++i)
          asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;"
                       :: "r"(sf0 + 16 + m * 4 * NB + i * 4),
                          "l"(tl::make_sf_smem_desc(pb + (i * NMMA + m) * 512)));
      }
    }
    tl::Tcgen05SMemDescriptor da, db;
    tl::initialize_tcgen05_descriptor(da, a, 1, 64, 0, 0, 2);
    tl::initialize_tcgen05_descriptor(db, b, 1, 64, 0, 0, 2);
    const uint32_t d = (*tmem) + c_col;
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

// One 16-bit K stage (up to 4 x K16 = 64 BF16 per 128 B row): n_k16 tcgen05.mma kind::f16 into
// tmem_c + c_col. Used for the fused LoRA-up term.
__device__ __forceinline__ void svdq_tl_f16_stage(const uint32_t* tmem, int c_col, const void* a,
                                                  const void* b, uint32_t idesc, int n_k16, int acc0) {
  if (cute::elect_one_sync()) {
    tl::Tcgen05SMemDescriptor da, db;
    tl::initialize_tcgen05_descriptor(da, a, 1, 64, 0, 0, 2);
    tl::initialize_tcgen05_descriptor(db, b, 1, 64, 0, 0, 2);
    const uint32_t d = (*tmem) + c_col;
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

// ---- 2-CTA (cta_group::2) variants: one elected thread of the *leader* CTA issues for the pair.
// A M = 256 x N = 256 MMA reads A rows [0, 128) from the leader's and [128, 256) from the peer's
// shared memory, and B rows [0, 128) / [128, 256) likewise (each CTA holds half of the W tile at
// the same smem offset); every CTA accumulates its own 128 rows x 256 columns in its own TMEM.
// Scale factors: each CTA copies its own A atoms and the full B atoms of its smem into its TMEM
// (tcgen05.cp.cta_group::2 runs the copy in both CTAs).
template <int NMMA>
__device__ __forceinline__ void svdq_tl_nvfp4_stage_2cta(const uint32_t* tmem, int c_col, const void* a,
                                                         const void* b, uint32_t idesc, int sf_col,
                                                         const void* sfa, const void* sfb, int acc0) {
  if (cute::elect_one_sync()) {
    const uint32_t sf0 = (*tmem) + sf_col;
    char* pa = const_cast<char*>(static_cast<const char*>(sfa));
    char* pb = const_cast<char*>(static_cast<const char*>(sfb));
#pragma unroll
    for (int m = 0; m < NMMA; ++m) {
      asm volatile("tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;"
                   :: "r"(sf0 + m * 4), "l"(tl::make_sf_smem_desc(pa + m * 512)));
#pragma unroll
      for (int i = 0; i < 2; ++i)
        asm volatile("tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;"
                     :: "r"(sf0 + 16 + m * 8 + i * 4),
                        "l"(tl::make_sf_smem_desc(pb + (i * NMMA + m) * 512)));
    }
    tl::Tcgen05SMemDescriptor da, db;
    tl::initialize_tcgen05_descriptor(da, a, 1, 64, 0, 0, 2);
    tl::initialize_tcgen05_descriptor(db, b, 1, 64, 0, 0, 2);
    const uint32_t d = (*tmem) + c_col;
#pragma unroll
    for (int m = 0; m < NMMA; ++m) {
      const uint64_t ad = uint64_t(da + m * 32);
      const uint64_t bd = uint64_t(db + m * 32);
      const uint32_t acc = (m == 0) ? uint32_t(acc0) : 1u;
      asm volatile(
          "{\n\t.reg .pred p;\n\t"
          "setp.ne.b32 p, %4, 0;\n\t"
          "tcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale.block16 [%0], %1, %2, %3, [%5], [%6], p;\n\t}\n"
          :: "r"(d), "l"(ad), "l"(bd), "r"(idesc), "r"(acc), "r"(sf0 + m * 4), "r"(sf0 + 16 + m * 8));
    }
  }
}

__device__ __forceinline__ void svdq_tl_f16_stage_2cta(const uint32_t* tmem, int c_col, const void* a,
                                                       const void* b, uint32_t idesc, int n_k16, int acc0) {
  if (cute::elect_one_sync()) {
    tl::Tcgen05SMemDescriptor da, db;
    tl::initialize_tcgen05_descriptor(da, a, 1, 64, 0, 0, 2);
    tl::initialize_tcgen05_descriptor(db, b, 1, 64, 0, 0, 2);
    const uint32_t d = (*tmem) + c_col;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      if (m < n_k16) {
        const uint64_t ad = uint64_t(da + m * 32);
        const uint64_t bd = uint64_t(db + m * 32);
        const uint32_t acc = (m == 0) ? uint32_t(acc0) : 1u;
        asm volatile(
            "{\n\t.reg .pred p;\n\t"
            "setp.ne.b32 p, %4, 0;\n\t"
            "tcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p;\n\t}\n"
            :: "r"(d), "l"(ad), "l"(bd), "r"(idesc), "r"(acc));
      }
    }
  }
}

// tcgen05.ld.32x32b.x32: 32 consecutive FP32 accumulator columns of this thread's TMEM lane.
__device__ __forceinline__ void svdq_tl_tmem_ld32(uint32_t taddr, uint32_t* r) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]),
        "=r"(r[7]), "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]),
        "=r"(r[14]), "=r"(r[15]), "=r"(r[16]), "=r"(r[17]), "=r"(r[18]), "=r"(r[19]),
        "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]), "=r"(r[24]), "=r"(r[25]),
        "=r"(r[26]), "=r"(r[27]), "=r"(r[28]), "=r"(r[29]), "=r"(r[30]), "=r"(r[31])
      : "r"(taddr));
}

// Epilogue of one 64-column sub-tile, executed by every thread of an epilogue warpgroup:
// thread t (0..127) owns accumulator row t (TMEM lane t; each warp reads its own 32-lane
// sub-partition with tcgen05.ld 32x32b), computes BF16(acc * s[c] + b[c]) for its 64 columns
// (one FMA, the rounding of the reference epilogue) and stores the 128 contiguous bytes of its
// output row with four 256-bit stores. POL selects the L2 policy of the output stream:
// 0 = default, 1 = evict_first (the output is never re-read by the GEMM, so it must not evict
// the operands that are), 2 = no_allocate in L1 only.
template <bool SCALE, bool BIAS, int POL>
__device__ __forceinline__ void svdq_tl_epi64(const uint32_t* tmem, int col, const float* sv,
                                              const void* bv, void* dst, int store) {
  uint32_t r[64];
  svdq_tl_tmem_ld32((*tmem) + col, r);
  svdq_tl_tmem_ld32((*tmem) + col + 32, r + 32);
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
  uint32_t o[32];
  const float2* s2 = reinterpret_cast<const float2*>(sv);
  const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(bv);
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    float x = __uint_as_float(r[2 * i]), y = __uint_as_float(r[2 * i + 1]);
    float2 bb = make_float2(0.f, 0.f);
    if constexpr (BIAS) bb = __bfloat1622float2(b2[i]);
    if constexpr (SCALE) {
      const float2 ss = s2[i];
      x = fmaf(x, ss.x, bb.x);
      y = fmaf(y, ss.y, bb.y);
    } else if constexpr (BIAS) {
      x += bb.x;
      y += bb.y;
    }
    __nv_bfloat162 h = __floats2bfloat162_rn(x, y);
    o[i] = *reinterpret_cast<uint32_t*>(&h);
  }
  if (store) {
    char* p = static_cast<char*>(dst);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if constexpr (POL == 1) {
        asm volatile("st.global.L1::no_allocate.L2::evict_first.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                     :: "l"(p + 32 * j), "r"(o[8 * j]), "r"(o[8 * j + 1]), "r"(o[8 * j + 2]), "r"(o[8 * j + 3]),
                        "r"(o[8 * j + 4]), "r"(o[8 * j + 5]), "r"(o[8 * j + 6]), "r"(o[8 * j + 7]) : "memory");
      } else if constexpr (POL == 2) {
        asm volatile("st.global.L1::no_allocate.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                     :: "l"(p + 32 * j), "r"(o[8 * j]), "r"(o[8 * j + 1]), "r"(o[8 * j + 2]), "r"(o[8 * j + 3]),
                        "r"(o[8 * j + 4]), "r"(o[8 * j + 5]), "r"(o[8 * j + 6]), "r"(o[8 * j + 7]) : "memory");
      } else {
        asm volatile("st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                     :: "l"(p + 32 * j), "r"(o[8 * j]), "r"(o[8 * j + 1]), "r"(o[8 * j + 2]), "r"(o[8 * j + 3]),
                        "r"(o[8 * j + 4]), "r"(o[8 * j + 5]), "r"(o[8 * j + 6]), "r"(o[8 * j + 7]) : "memory");
      }
    }
  }
}
#endif
"""

QUANT_HELPERS = r"""
#ifndef SVDQ_TL_QUANT_HELPERS
#define SVDQ_TL_QUANT_HELPERS
#include <cuda_bf16.h>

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
// rs[i] = rcp.approx.ftz(smooth[i]): with it, x * rs equals the producers' __fdividef(x, smooth)
// (div.approx.f32 is defined as a * rcp.approx(b)) at one FMUL per element.
__device__ __forceinline__ float svdq_tl_rcp_smooth(const void* smooth, int i) {
  return svdq_tl_rcp_approx(__bfloat162float(static_cast<const __nv_bfloat16*>(smooth)[i]));
}

__device__ __forceinline__ uint32_t svdq_tl_smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ uint4 svdq_tl_lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
__device__ __forceinline__ float4 svdq_tl_lds128f(uint32_t a) {
  float4 v;
  asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a));
  return v;
}
__device__ __forceinline__ void svdq_tl_mbar_arrive(void* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(svdq_tl_smem_u32(bar)) : "memory");
}
// One arrival per warp (the barrier counts arriving warps).
__device__ __forceinline__ void svdq_tl_warp_arrive(void* bar) {
  __syncwarp();
  if ((threadIdx.x & 31) == 0) svdq_tl_mbar_arrive(bar);
}

// NVFP4 quantization of one 64-column half row of a 128 x 128 activation unit, read from the
// unit's [128, 64] BF16 K-major SWIZZLE_128B TMA box (16 B chunk j of row r lives at
// r * 128 + ((j ^ (r & 7)) << 4)). Four 16-element blocks -> 32 code bytes + 4 UE4M3 scale bytes
// (exactly the row's u32 word of the 128x4 scale atom of this 64-K block).
// Arithmetic of the native/CuTe producers: x_s = bf16(x * rcp(smooth)), scale = fminf(amax/6, 448),
// q = cvt.rn.satfinite.e2m1x2(x_s * rcp.approx(scale)), sf = cvt.rn.satfinite.e4m3(scale).
// store: bit 0 -> write the codes, bit 1 -> write the scale word (zero when bit 0 is clear,
// i.e. rows past M inside the last 128-row block keep a well-defined atom).
template <bool SMOOTH>
__device__ __forceinline__ void svdq_tl_quant_row64(const void* box, const void* rs, int r,
                                                    void* q_dst, void* sf_dst, int store) {
  const uint32_t row = svdq_tl_smem_u32(box) + r * 128;
  const uint32_t rsa = SMOOTH ? svdq_tl_smem_u32(rs) : 0u;
  uint32_t codes[8];
  uint32_t sfw = 0;
#pragma unroll
  for (int b = 0; b < 4; ++b) {
    const uint4 q0 = svdq_tl_lds128(row + (((2 * b) ^ (r & 7)) << 4));
    const uint4 q1 = svdq_tl_lds128(row + (((2 * b + 1) ^ (r & 7)) << 4));
    const uint32_t w[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
    float v[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[i]));
      v[2 * i] = f.x;
      v[2 * i + 1] = f.y;
    }
    if constexpr (SMOOTH) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float4 s = svdq_tl_lds128f(rsa + (16 * b + 4 * i) * 4);
        const float m[4] = {s.x, s.y, s.z, s.w};
#pragma unroll
        for (int jj = 0; jj < 4; ++jj)
          v[4 * i + jj] = __bfloat162float(__float2bfloat16_rn(v[4 * i + jj] * m[jj]));
      }
    }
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
      codes[2 * b + h] = u;
    }
    sfw |= svdq_tl_e4m3(scale) << (8 * b);
  }
  if (store & 1) {
    uint4* q = static_cast<uint4*>(q_dst);
    q[0] = make_uint4(codes[0], codes[1], codes[2], codes[3]);
    q[1] = make_uint4(codes[4], codes[5], codes[6], codes[7]);
  }
  if (store & 2) *static_cast<uint32_t*>(sf_dst) = (store & 1) ? sfw : 0u;
}

// Staged variant: the 32 code bytes of half h go to chunks 2h, 2h + 1 of row r of a 128 B-row
// SWIZZLE_128B staging tile (the TMA-store source of a 256-column group), the scale word to the
// u32 staging atom of half h. Rows past M (store == 0) stage zero scales and zero codes.
template <bool SMOOTH>
__device__ __forceinline__ void svdq_tl_quant_row64_st(const void* box, const void* rs, int r, int h,
                                                       void* q_stage, void* sf_slot, int store) {
  const uint32_t row = svdq_tl_smem_u32(box) + r * 128;
  const uint32_t rsa = SMOOTH ? svdq_tl_smem_u32(rs) : 0u;
  uint32_t codes[8];
  uint32_t sfw = 0;
#pragma unroll
  for (int b = 0; b < 4; ++b) {
    const uint4 q0 = svdq_tl_lds128(row + (((2 * b) ^ (r & 7)) << 4));
    const uint4 q1 = svdq_tl_lds128(row + (((2 * b + 1) ^ (r & 7)) << 4));
    const uint32_t w[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
    float v[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[i]));
      v[2 * i] = f.x;
      v[2 * i + 1] = f.y;
    }
    if constexpr (SMOOTH) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float4 s = svdq_tl_lds128f(rsa + (16 * b + 4 * i) * 4);
        const float m[4] = {s.x, s.y, s.z, s.w};
#pragma unroll
        for (int jj = 0; jj < 4; ++jj)
          v[4 * i + jj] = __bfloat162float(__float2bfloat16_rn(v[4 * i + jj] * m[jj]));
      }
    }
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(v[i]));
    const float scale = fminf(amax / 6.0f, 448.0f);
    const float rscale = svdq_tl_rcp_approx(scale);
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      uint32_t u = 0;
#pragma unroll
      for (int p = 0; p < 4; ++p)
        u |= svdq_tl_e2m1x2(v[8 * hh + 2 * p] * rscale, v[8 * hh + 2 * p + 1] * rscale) << (8 * p);
      codes[2 * b + hh] = u;
    }
    sfw |= svdq_tl_e4m3(scale) << (8 * b);
  }
  if (!store) {
#pragma unroll
    for (int i = 0; i < 8; ++i) codes[i] = 0u;
    sfw = 0u;
  }
  char* qs = static_cast<char*>(q_stage) + r * 128;
  *reinterpret_cast<uint4*>(qs + (((2 * h) ^ (r & 7)) << 4)) = make_uint4(codes[0], codes[1], codes[2], codes[3]);
  *reinterpret_cast<uint4*>(qs + (((2 * h + 1) ^ (r & 7)) << 4)) = make_uint4(codes[4], codes[5], codes[6], codes[7]);
  *static_cast<uint32_t*>(sf_slot) = sfw;
}
__device__ __forceinline__ void svdq_tl_fence_async_smem() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

// tcgen05.ld 32x32b.x16 (16 consecutive FP32 columns of this thread's TMEM lane).
__device__ __forceinline__ void svdq_tl_tmem_ld16(uint32_t taddr, float* f) {
  uint32_t* r = reinterpret_cast<uint32_t*>(f);
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]),
        "=r"(r[7]), "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]),
        "=r"(r[14]), "=r"(r[15])
      : "r"(taddr));
}

// LoRA-down drain of one row-block segment, executed by the 128 threads of the drain warpgroup
// (thread t owns accumulator row t = TMEM lane t). A row block whose K range is split over n
// CTAs is reduced deterministically: every contributor stores its FP32 partial into slot j of
// `part`, fences, and bumps the block's counter; the last arriver sums the n slots in slot order
// (its own from registers), writes the BF16 row of D and resets the counter for the next launch.
// RANK = LoRA rank (multiple of 16), RD = row stride of D (>= RANK; columns past RANK are zeroed).
template <int RANK, int RD>
__device__ __forceinline__ void svdq_tl_lora_finish(const uint32_t* tmem, int col, int j, int n,
                                                    int row_valid, void* d_row, float* part_base,
                                                    int part_stride, int* counter, int* flag,
                                                    int bar_id) {
  // The accumulator stays in TMEM and is walked in 16-column chunks (an `acc[RANK]` register array
  // spilled to local memory for RANK = 128 and made the drain the slowest part of the producer).
  const int t = threadIdx.x & 127;
  const uint32_t taddr = (*tmem) + col;
  uint32_t* d = static_cast<uint32_t*>(d_row);
  float* mine = part_base + (size_t)j * part_stride + (size_t)t * RANK;
  if (n > 1) {
#pragma unroll
    for (int c = 0; c < RANK; c += 16) {
      float acc[16];
      svdq_tl_tmem_ld16(taddr + c, acc);
      asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
      for (int i = 0; i < 16; i += 4)
        *reinterpret_cast<float4*>(mine + c + i) = make_float4(acc[i], acc[i + 1], acc[i + 2], acc[i + 3]);
    }
    __threadfence();
    asm volatile("bar.sync %0, 128;" :: "r"(bar_id) : "memory");
    if (t == 0) *flag = (atomicAdd(counter, 1) == n - 1) ? 1 : 0;
    asm volatile("bar.sync %0, 128;" :: "r"(bar_id) : "memory");
    if (*flag == 0) return;
    __threadfence();
  }
#pragma unroll
  for (int c = 0; c < RD; c += 32) {  // 32 columns per step: more independent loads in flight
    float sum[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) sum[i] = 0.f;
    if (c < RANK) {
      if (n > 1) {
#pragma unroll 2
        for (int jj = 0; jj < n; ++jj) {  // fixed slot order keeps the result deterministic
          const float4* p = reinterpret_cast<const float4*>(part_base + (size_t)jj * part_stride +
                                                            (size_t)t * RANK + c);
          float4 v[8];
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            if (c + 4 * i < RANK) v[i] = __ldcg(p + i);
            else v[i] = make_float4(0.f, 0.f, 0.f, 0.f);
          }
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            sum[4 * i] += v[i].x; sum[4 * i + 1] += v[i].y; sum[4 * i + 2] += v[i].z; sum[4 * i + 3] += v[i].w;
          }
        }
      } else {
        svdq_tl_tmem_ld16(taddr + c, sum);
        if (c + 16 < RANK) svdq_tl_tmem_ld16(taddr + c + 16, sum + 16);
        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
      }
    }
    if (row_valid) {
#pragma unroll
      for (int i = 0; i < 32; i += 8) {
        uint32_t w[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          __nv_bfloat162 h = __floats2bfloat162_rn(sum[i + 2 * q], sum[i + 2 * q + 1]);
          w[q] = *reinterpret_cast<uint32_t*>(&h);
        }
        *reinterpret_cast<uint4*>(d + (c + i) / 2) = make_uint4(w[0], w[1], w[2], w[3]);
      }
    }
  }
  if (n > 1 && t == 0) *counter = 0;
}
#endif
"""

__all__ = ["nvfp4_instr_desc", "f16_instr_desc", "MMA_HELPERS", "QUANT_HELPERS"]
