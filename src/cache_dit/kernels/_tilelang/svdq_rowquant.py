"""Row-parallel NVFP4 activation producer for small M, with the preceding element-wise op fused.

The persistent producer of :mod:`.svdq_quant` splits ``ceil(M / 128) x ceil(K / 256)`` work units
over the SMs. At small M (a batch-1 ViT has M = 197, two 128-row blocks) most units of a row block
land on different CTAs, and the LoRA-down partial sums then go through global memory and an
arrival counter; that reduction, not the quantization, dominates its ~10 us per layer on Thor.

This producer gives every CTA ``rows`` (<= 16) whole rows instead, so no cross-CTA reduction
exists (``rows = ceil(M / #SMs)`` puts every SM to work):

* element-wise phase (8 BF16 per lane and step, one warp per 256-column segment of a row, or one
  warp per row for ``layernorm``): optionally the residual add ``h = in0 + in1`` (the BF16 sum is
  written back), then the op that produces the linear layer's input -- ``layernorm`` (two-pass FP32
  statistics over the row), ``gelu`` (erf form) or nothing -- rounded to BF16 like the unfused
  PyTorch op; then smoothing and NVFP4 quantization with exactly the arithmetic of
  :mod:`.svdq_quant` (bit-identical codes and scales for the same input), written in the tiled code
  layout and the 128x4 scale atoms the GEMM consumes;
* LoRA-down ``D = x @ proj_down`` on a 16-row tile (rows past ``rows`` are zero) with warp-level BF16
  ``mma.sync`` (FP32 accumulation) from shared memory: the BF16 ``x`` tile is written by the
  element-wise phase, ``proj_down^T`` is streamed in with ``cp.async`` (issued before the
  element-wise phase, double-buffered when K is processed in several chunks). The 16 warps split
  the rank columns and K; the K partials are summed in a fixed order, so the result is
  deterministic.

Rows past M inside the last 128-row block get zero codes and zero scales. ``K`` must be a multiple
of 256 (tiled codes); ``layernorm`` processes the whole row in one chunk.
"""

from __future__ import annotations

from ._compile import TLKernel, cached_builder, compile_prim, num_sms
from ._layouts import ceil_div
from ._ptx import QUANT_HELPERS

MODES = {"none": 0, "layernorm": 1, "gelu": 2}
GELU_TABLE_SIZE = 2 * 12 * 128  # sign x exponents 118..129 x 128 mantissas (BF16)
MAX_ROWS = 16
_NW = 16  # warps per CTA
_SMEM_BUDGET = 226 * 1024  # Thor: 227 KB opt-in per block

ROWQUANT_SRC = r"""
#ifndef SVDQ_TL_ROWQUANT
#define SVDQ_TL_ROWQUANT
#include <cuda_bf16.h>

__device__ __forceinline__ float svdq_rq_bf16r(float x) {  // round to BF16, back to fp32
  return __bfloat162float(__float2bfloat16_rn(x));
}
__device__ __forceinline__ void svdq_rq_unpack8(const uint4 u, float* f) {
  const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 p = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[i]));
    f[2 * i] = p.x;
    f[2 * i + 1] = p.y;
  }
}
__device__ __forceinline__ uint4 svdq_rq_pack8(const float* f) {
  uint32_t w[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    __nv_bfloat162 h = __floats2bfloat162_rn(f[2 * i], f[2 * i + 1]);
    w[i] = *reinterpret_cast<uint32_t*>(&h);
  }
  return make_uint4(w[0], w[1], w[2], w[3]);
}
// BF16 GELU (exact erf form, as torch.nn.functional.gelu on BF16) of a BF16 value given as fp32,
// from a table over the exponents where no closed form holds (checked exhaustively over all BF16
// inputs, see gelu_table()): |x| < 2^-9 -> x / 2; x >= 4 -> x; x <= -8 -> -0; otherwise
// table[((sign * 12 + exponent - 118) << 7) | mantissa]. Subnormal inputs flush to zero (fast math).
__device__ __forceinline__ float svdq_rq_gelu_tab(float x, const uint16_t* tab) {
  const uint32_t h = __float_as_uint(x) >> 16;
  const int e = (h >> 7) & 0xFF;
  const int s = h >> 15;
  const int i = ((s * 12 + min(max(e - 118, 0), 11)) << 7) | (h & 0x7F);
  const float t = __uint_as_float(static_cast<uint32_t>(tab[i]) << 16);
  if (e < 118) return x * 0.5f;
  if (e >= 129 + s) return s ? -0.0f : x;
  return t;
}
__device__ __forceinline__ float svdq_rq_warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ void svdq_rq_ldsm_x4(uint32_t addr, uint32_t* a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(addr));
}
__device__ __forceinline__ void svdq_rq_ldsm_x2(uint32_t addr, uint32_t* a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
               : "=r"(a[0]), "=r"(a[1]) : "r"(addr));
}
__device__ __forceinline__ void svdq_rq_mma(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
      "{%8, %9}, {%0, %1, %2, %3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void svdq_rq_cp16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void svdq_rq_cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void svdq_rq_cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }

// NVFP4 quantization of 8 consecutive elements (columns c .. c + 7 of row r; lanes 2p, 2p + 1 share
// a 16-element block) with the producers' arithmetic (see svdq_tl_quant_row64_st), plus the
// 4-byte code store and (lane 8m) the scale word of blocks 4m .. 4m + 3. Executed by a full warp
// for one 256-column segment (lane = column / 8 inside the segment).
template <int K, bool SMOOTH>
__device__ __forceinline__ void svdq_rq_quant8(const float* v, const float* rs, int r, int c, int lane,
                                               bool valid, uint8_t* q, uint8_t* qs) {
  float xv[8];
  if constexpr (SMOOTH) {
    const float4 s0 = *reinterpret_cast<const float4*>(rs + c);
    const float4 s1 = *reinterpret_cast<const float4*>(rs + c + 4);
    const float m[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
#pragma unroll
    for (int e = 0; e < 8; ++e) xv[e] = svdq_rq_bf16r(v[e] * m[e]);
  } else {
#pragma unroll
    for (int e = 0; e < 8; ++e) xv[e] = v[e];
  }
  float amax = 0.f;
#pragma unroll
  for (int e = 0; e < 8; ++e) amax = fmaxf(amax, fabsf(xv[e]));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
  const float scale = fminf(amax / 6.0f, 448.0f);
  const float rscale = svdq_tl_rcp_approx(scale);
  uint32_t u = 0;
#pragma unroll
  for (int p = 0; p < 4; ++p) u |= svdq_tl_e2m1x2(xv[2 * p] * rscale, xv[2 * p + 1] * rscale) << (8 * p);
  uint32_t sf = svdq_tl_e4m3(scale);
  if (!valid) u = 0u, sf = 0u;
  // Tiled codes: row r, column c -> ((r / 128 * K / 256 + c / 256) * 128 + r % 128) * 128 + (c % 256) / 2.
  *reinterpret_cast<uint32_t*>(q + ((size_t)((r >> 7) * (K / 256) + (c >> 8)) * 128 + (r & 127)) * 128 +
                               ((c & 255) >> 1)) = u;
  const int base = lane & ~7;
  const uint32_t s1 = __shfl_sync(0xffffffffu, sf, base + 2);
  const uint32_t s2 = __shfl_sync(0xffffffffu, sf, base + 4);
  const uint32_t s3 = __shfl_sync(0xffffffffu, sf, base + 6);
  if ((lane & 7) == 0) {
    // 128x4 atoms: row r, 4-block word j -> (r / 128) * (K / 16 * 128) + j * 512 + 16 (r % 32) + 4 ((r / 32) % 4).
    const int j = c >> 6;
    *reinterpret_cast<uint32_t*>(qs + (size_t)(r >> 7) * (K / 16 * 128) + (size_t)j * 512 + 16 * (r & 31) +
                                 4 * ((r >> 5) & 3)) = sf | (s1 << 8) | (s2 << 16) | (s3 << 24);
  }
}

// One CTA = ROWS rows starting at blockIdx.x * ROWS; 512 threads (16 warps).
//   MODE: 0 = x = in0, 1 = layernorm(in0 [+ in1]) with gamma_ / beta_, 2 = gelu(in0) with the
//         BF16 GELU table in gamma_ (GELU_TAB entries, see svdq_rq_gelu_tab)
//   RESID: in1 is added to in0 first and the BF16 sum is written to hout (MODE 1)
//   KP: proj_down^T columns per shared-memory chunk (divides K; K / KP > 1 -> double-buffered)
//   RANK / RD: LoRA rank (multiple of 16, 0 = none) / row stride of D (columns >= RANK are zeroed)
//   NG: warp groups splitting the RANK / 8 n-tiles (the other 16 / NG groups split K)
// Shared memory: [x tile 16 x (K + 8) bf16][rs f32 K][gamma, beta bf16 K | GELU table][pd NBUF x RANK x (KP + 8) bf16]
// Rows ROWS..15 of the 16-row MMA tile are never written: they only feed accumulator rows that are
// discarded.
template <int M, int K, int KP, int ROWS, int RANK, int RD, int NG, int MODE, bool RESID, bool SMOOTH>
__device__ __forceinline__ void svdq_tl_rowquant(const void* in0_, const void* in1_, void* hout_,
                                                 const void* gamma_, const void* beta_, float eps,
                                                 const void* rs_, const void* pd_, void* q_,
                                                 void* qs_, void* d_, void* smem_) {
  constexpr int NW = 16;
  constexpr int SEGS = K / 256;      // 256-column segments per row
  constexpr int XS = K + 8;          // smem row strides (elements): +16 B keeps ldmatrix conflict-free
  constexpr int PS = KP + 8;
  constexpr int NPC = K / KP;        // proj_down chunks
  constexpr int NBUF = NPC > 1 ? 2 : 1;
  constexpr int NT = RANK / 8;       // n-tiles of 8 rank columns, split over NG warp groups
  constexpr int NTG = NT > 0 ? NT / NG : 2;  // n-tiles per warp (even: x4 B loads)
  constexpr int KG = NW / NG;                // K groups
  constexpr int M_PAD = (M + 127) / 128 * 128;
  constexpr int ITEMS = (ROWS * SEGS + NW - 1) / NW;  // (row, segment) items per warp
  constexpr int GELU_TAB = 2 * 12 * 128;
  constexpr int VEC_BYTES = (SMOOTH ? 4 * K : 0) + (MODE == 1 ? 4 * K : 0) + (MODE == 2 ? 2 * GELU_TAB : 0);
  static_assert(K % 256 == 0 && KP % 64 == 0 && K % KP == 0, "K / KP");
  static_assert(ROWS >= 1 && ROWS <= 16, "rows");
  static_assert(RANK % 16 == 0 && NW % NG == 0 && (NT == 0 || (NT % NG == 0 && NTG % 2 == 0)), "rank");

  const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int r0 = blockIdx.x * ROWS;
  const __nv_bfloat16* in0 = static_cast<const __nv_bfloat16*>(in0_);
  const __nv_bfloat16* in1 = static_cast<const __nv_bfloat16*>(in1_);
  __nv_bfloat16* hout = static_cast<__nv_bfloat16*>(hout_);
  const __nv_bfloat16* pd = static_cast<const __nv_bfloat16*>(pd_);
  uint8_t* q = static_cast<uint8_t*>(q_);
  uint8_t* qs = static_cast<uint8_t*>(qs_);
  char* sm = static_cast<char*>(smem_);
  __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(sm);
  float* rs_s = reinterpret_cast<float*>(sm + 16 * XS * 2);
  __nv_bfloat16* gm_s = reinterpret_cast<__nv_bfloat16*>(sm + 16 * XS * 2 + (SMOOTH ? 4 * K : 0));
  __nv_bfloat16* bt_s = gm_s + K;
  const uint16_t* gelu_s = reinterpret_cast<const uint16_t*>(gm_s);
  const uint32_t xs_addr = static_cast<uint32_t>(__cvta_generic_to_shared(sm));
  const uint32_t pd_addr = xs_addr + 16 * XS * 2 + VEC_BYTES;

  // ---- asynchronous copies: per-column vectors (group 0), proj_down^T chunks 0 and 1
  {
    const uint32_t v_addr = xs_addr + 16 * XS * 2;
    if constexpr (SMOOTH)
      for (int i = threadIdx.x; i < K / 4; i += 32 * NW) svdq_rq_cp16(v_addr + i * 16, static_cast<const float*>(rs_) + 4 * i);
    const uint32_t g_addr = v_addr + (SMOOTH ? 4 * K : 0);
    if constexpr (MODE == 1) {
      for (int i = threadIdx.x; i < K / 8; i += 32 * NW) {
        svdq_rq_cp16(g_addr + i * 16, static_cast<const __nv_bfloat16*>(gamma_) + 8 * i);
        svdq_rq_cp16(g_addr + 2 * K + i * 16, static_cast<const __nv_bfloat16*>(beta_) + 8 * i);
      }
    } else if constexpr (MODE == 2) {
      for (int i = threadIdx.x; i < GELU_TAB / 8; i += 32 * NW)
        svdq_rq_cp16(g_addr + i * 16, static_cast<const uint16_t*>(gamma_) + 8 * i);
    }
    svdq_rq_cp_commit();
  }
  auto prefetch = [&](int ch, int b) {  // proj_down^T columns [ch * KP, (ch + 1) * KP) -> buffer b
#pragma unroll 1
    for (int n = w; n < RANK; n += NW) {  // a warp per row of proj_down^T
      const __nv_bfloat16* src = pd + (size_t)n * K + ch * KP;
      const uint32_t dst = pd_addr + (b * RANK + n) * PS * 2;
#pragma unroll
      for (int c = 8 * lane; c < KP; c += 256) svdq_rq_cp16(dst + c * 2, src + c);
    }
    svdq_rq_cp_commit();
  };
  if constexpr (RANK > 0) {
    prefetch(0, 0);
    if constexpr (NPC > 1) prefetch(1, 1);
  }

  // ---- element-wise phase: all global loads of this warp are issued before the first use
  if constexpr (MODE == 1) {
    constexpr int NV = K / 256;
    const int r = r0 + w;
    const bool valid = w < ROWS && r < M;
    uint4 raw0[NV], raw1[NV];
    if (valid) {
#pragma unroll
      for (int i = 0; i < NV; ++i) {
        raw0[i] = *reinterpret_cast<const uint4*>(in0 + (size_t)r * K + 8 * (lane + 32 * i));
        if constexpr (RESID) raw1[i] = *reinterpret_cast<const uint4*>(in1 + (size_t)r * K + 8 * (lane + 32 * i));
      }
    }
    if constexpr (RANK > 0) { if constexpr (NPC > 1) svdq_rq_cp_wait<2>(); else svdq_rq_cp_wait<1>(); }
    else svdq_rq_cp_wait<0>();
    __syncthreads();
    if (w < ROWS) {
      float v[NV][8];
      if (valid) {
#pragma unroll
        for (int i = 0; i < NV; ++i) {
          svdq_rq_unpack8(raw0[i], v[i]);
          if constexpr (RESID) {
            float b[8];
            svdq_rq_unpack8(raw1[i], b);
#pragma unroll
            for (int e = 0; e < 8; ++e) v[i][e] = svdq_rq_bf16r(v[i][e] + b[e]);
            *reinterpret_cast<uint4*>(hout + (size_t)r * K + 8 * (lane + 32 * i)) = svdq_rq_pack8(v[i]);
          }
        }
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < NV; ++i)
#pragma unroll
          for (int e = 0; e < 8; ++e) s += v[i][e];
        const float mean = svdq_rq_warp_sum(s) * (1.0f / K);
        float s2 = 0.f;
#pragma unroll
        for (int i = 0; i < NV; ++i)
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            const float d = v[i][e] - mean;
            s2 += d * d;
          }
        const float rstd = rsqrtf(svdq_rq_warp_sum(s2) * (1.0f / K) + eps);
#pragma unroll
        for (int i = 0; i < NV; ++i) {
          const int c = 8 * (lane + 32 * i);
          float gm[8], bt[8];
          svdq_rq_unpack8(*reinterpret_cast<const uint4*>(gm_s + c), gm);
          svdq_rq_unpack8(*reinterpret_cast<const uint4*>(bt_s + c), bt);
#pragma unroll
          for (int e = 0; e < 8; ++e) v[i][e] = svdq_rq_bf16r(fmaf(gm[e], rstd * (v[i][e] - mean), bt[e]));
        }
      } else {
#pragma unroll
        for (int i = 0; i < NV; ++i)
#pragma unroll
          for (int e = 0; e < 8; ++e) v[i][e] = 0.f;
      }
#pragma unroll
      for (int i = 0; i < NV; ++i) {
        const int c = 8 * (lane + 32 * i);
        if constexpr (RANK > 0) *reinterpret_cast<uint4*>(xs + w * XS + c) = svdq_rq_pack8(v[i]);
        if (r < M_PAD) svdq_rq_quant8<K, SMOOTH>(v[i], rs_s, r, c, lane, valid, q, qs);
      }
    }
  } else {
    uint4 raw[ITEMS];
#pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
      const int it = w + NW * j;
      const int r = r0 + it / SEGS;
      if (it < ROWS * SEGS && r < M)
        raw[j] = *reinterpret_cast<const uint4*>(in0 + (size_t)r * K + (it % SEGS) * 256 + 8 * lane);
    }
    if constexpr (RANK > 0) { if constexpr (NPC > 1) svdq_rq_cp_wait<2>(); else svdq_rq_cp_wait<1>(); }
    else svdq_rq_cp_wait<0>();
    __syncthreads();
#pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
      const int it = w + NW * j;
      if (it < ROWS * SEGS) {
        const int rl = it / SEGS;
        const int r = r0 + rl;
        const bool valid = r < M;
        const int c = (it % SEGS) * 256 + 8 * lane;
        float v[8];
        if (!valid) raw[j] = make_uint4(0, 0, 0, 0);
        svdq_rq_unpack8(raw[j], v);
        if constexpr (MODE == 2) {
#pragma unroll
          for (int e = 0; e < 8; ++e) v[e] = svdq_rq_gelu_tab(v[e], gelu_s);
        }
        if constexpr (RANK > 0) {
          if constexpr (MODE == 0) *reinterpret_cast<uint4*>(xs + rl * XS + c) = raw[j];
          else *reinterpret_cast<uint4*>(xs + rl * XS + c) = svdq_rq_pack8(v);
        }
        if (r < M_PAD) svdq_rq_quant8<K, SMOOTH>(v, rs_s, r, c, lane, valid, q, qs);
      }
    }
  }

  // Rows past M inside the last 128-row block: zero codes and scales (the GEMM reads whole blocks).
  for (int pr = M + blockIdx.x * NW + w; pr < M_PAD; pr += gridDim.x * NW) {
#pragma unroll 1
    for (int cb = 0; cb < K / 256; ++cb)
      *reinterpret_cast<uint32_t*>(q + ((size_t)((pr >> 7) * (K / 256) + cb) * 128 + (pr & 127)) * 128 + 4 * lane) = 0u;
    for (int j = lane; j < K / 64; j += 32)
      *reinterpret_cast<uint32_t*>(qs + (size_t)(pr >> 7) * (K / 16 * 128) + (size_t)j * 512 + 16 * (pr & 31) +
                                   4 * ((pr >> 5) & 3)) = 0u;
  }

  if constexpr (RANK > 0) {
    // ------------------------------------------------------------------ LoRA-down (mma.sync)
    const int ng = w % NG, kg = w / NG;
    const int g = lane >> 2, t = lane & 3;
    float acc[NTG][4];
#pragma unroll
    for (int i = 0; i < NTG; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
    const uint32_t a_addr = xs_addr + ((lane & 15) * XS + (lane >> 4) * 8) * 2;
    // B (proj_down^T rows = n, K-major): x4 = (n-tile 2j: k0, k0 + 8), (n-tile 2j + 1: k0, k0 + 8)
    const uint32_t b_lane = ((ng * NTG * 8 + (lane & 7) + ((lane >> 4) << 3)) * PS + ((lane >> 3) & 1) * 8) * 2;
#pragma unroll 1
    for (int p = 0; p < NPC; ++p) {
      if (p + 1 < NPC) svdq_rq_cp_wait<1>(); else svdq_rq_cp_wait<0>();
      __syncthreads();  // chunk p of proj_down^T (and, at p = 0, the x tile) visible to all warps
      const uint32_t b_addr = pd_addr + (p % NBUF) * RANK * PS * 2 + b_lane;
#pragma unroll 2
      for (int ks = kg; ks < KP / 16; ks += KG) {
        uint32_t a[4];
        svdq_rq_ldsm_x4(a_addr + (p * KP / 16 + ks) * 32, a);
#pragma unroll
        for (int j = 0; j < NTG / 2; ++j) {
          uint32_t b[4];
          svdq_rq_ldsm_x4(b_addr + (j * 16 * PS) * 2 + ks * 32, b);
          svdq_rq_mma(acc[2 * j], a, b[0], b[1]);
          svdq_rq_mma(acc[2 * j + 1], a, b[2], b[3]);
        }
      }
      if (p + 2 < NPC) {
        __syncthreads();  // buffer p % 2 is free
        prefetch(p + 2, p % NBUF);
      }
    }
    __syncthreads();
    // Partials [KG][16][RANK] (aliasing the shared-memory tiles), summed in K-group order.
    float* part = reinterpret_cast<float*>(sm);
#pragma unroll
    for (int n = 0; n < NTG; ++n) {
      const int col = (ng * NTG + n) * 8 + 2 * t;
      *reinterpret_cast<float2*>(part + (kg * 16 + g) * RANK + col) = make_float2(acc[n][0], acc[n][1]);
      *reinterpret_cast<float2*>(part + (kg * 16 + g + 8) * RANK + col) = make_float2(acc[n][2], acc[n][3]);
    }
    __syncthreads();
    uint32_t* d = static_cast<uint32_t*>(d_);
#pragma unroll 1
    for (int e = threadIdx.x; e < ROWS * (RD / 2); e += 32 * NW) {
      const int row = e / (RD / 2), col = 2 * (e % (RD / 2));
      const int gr = r0 + row;
      float sx = 0.f, sy = 0.f;
      if (col < RANK) {
#pragma unroll
        for (int k = 0; k < KG; ++k) {
          const float2 pv = *reinterpret_cast<const float2*>(part + (k * 16 + row) * RANK + col);
          sx += pv.x;
          sy += pv.y;
        }
      }
      if (gr < M) {
        __nv_bfloat162 h = __floats2bfloat162_rn(sx, sy);
        d[(size_t)gr * (RD / 2) + col / 2] = *reinterpret_cast<uint32_t*>(&h);
      }
    }
  }
}
#endif
"""


def n_groups(rank: int) -> int:
  """Warp groups splitting the ``rank / 8`` n-tiles of the LoRA-down (each gets an even count)."""

  nt = rank // 8
  for ng in (4, 2, 1):
    if nt and nt % ng == 0 and (nt // ng) % 2 == 0:
      return ng
  return 1


def _plan(k: int, rank: int, mode: str, smooth: bool = True) -> tuple[int, int] | None:
  """``(proj_down chunk columns KP, shared-memory bytes)`` or ``None`` if nothing fits."""

  xs = 16 * (k + 8) * 2
  vec = (4 * k if smooth else 0) + (4 * k if mode == "layernorm" else 0) + (
    2 * GELU_TABLE_SIZE if mode == "gelu" else 0)
  part = (_NW // n_groups(rank)) * 16 * rank * 4
  if rank == 0:
    smem = xs + vec
    return (k, smem) if smem <= _SMEM_BUDGET else None
  for kp in [c for c in range(k, 0, -64) if k % c == 0]:
    nbuf = 2 if kp < k else 1
    smem = max(xs + vec + nbuf * rank * (kp + 8) * 2, part)
    if smem <= _SMEM_BUDGET:
      return kp, smem
  return None


_GELU_TABLES: dict = {}


def gelu_table(device) -> "torch.Tensor":
  """BF16 bits ``uint16 [GELU_TABLE_SIZE]`` of ``F.gelu`` for the ``gelu`` mode (cached per device).

  Entry ``((sign * 12 + exponent - 118) << 7) | mantissa`` is PyTorch's BF16 GELU of that BF16
  value, so the fused GELU is bit-identical to ``torch.nn.functional.gelu``. Outside exponents
  118..129 the kernel uses closed forms; this function checks them against PyTorch for all 65536
  BF16 inputs once.
  """

  import torch
  import torch.nn.functional as F

  device = torch.device(device)
  key = (device.type, device.index)
  tab = _GELU_TABLES.get(key)
  if tab is None:
    sign = torch.arange(2, device=device).view(2, 1, 1)
    exp = torch.arange(118, 130, device=device).view(1, 12, 1)
    man = torch.arange(128, device=device).view(1, 1, 128)
    bits = ((sign << 15) | (exp << 7) | man).reshape(-1).to(torch.int32)
    x = bits.to(torch.int16).view(torch.bfloat16)
    tab = F.gelu(x).view(torch.int16).to(torch.int32).bitwise_and(0xFFFF).to(torch.uint16)
    # closed forms of the kernel, checked on every finite BF16 value
    allx = torch.arange(65536, device=device, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    ref = F.gelu(allx).view(torch.int16)
    h = torch.arange(65536, device=device, dtype=torch.int32)
    e, s = (h >> 7) & 0xFF, h >> 15
    xf = allx.float()
    closed = torch.where(e < 118, xf * 0.5, torch.where(s == 1, torch.full_like(xf, -0.0), xf))
    use_closed = (e < 118) | (e >= 129 + s)
    use_closed &= torch.isfinite(xf) & (e > 0)  # subnormals flush to zero in the kernel
    bad = (closed.to(torch.bfloat16).view(torch.int16) != ref) & use_closed
    if bool(bad.any()):
      raise AssertionError(f"GELU closed forms differ from F.gelu on {int(bad.sum())} BF16 values")
    tab = tab.contiguous()
    _GELU_TABLES[key] = tab
  return tab


def supports(m: int, k: int, rank: int, mode: str = "none") -> bool:
  """Whether the row-parallel producer handles this shape."""

  if k % 256 or rank % 16 or rank > 256 or mode not in MODES:
    return False
  if mode == "layernorm" and k > 2048:  # the row lives in registers (k / 32 floats per lane)
    return False
  return _plan(k, rank, mode) is not None


def default_rows(m: int) -> int:
  """Rows per CTA: spread M over all SMs (at most 16 rows, the MMA tile)."""

  return max(1, min(MAX_ROWS, ceil_div(m, num_sms())))


def make_rowquant_w4a4(M: int,
                       K: int,
                       rank: int,
                       R_pad: int,
                       *,
                       mode: str = "none",
                       resid: bool = False,
                       smooth: bool = True,
                       eps: float = 1e-6,
                       rows: int | None = None):
  """Build the row-parallel producer PrimFunc.

  :param M: Rows (tokens).
  :param K: Input features (multiple of 256).
  :param rank: LoRA rank (multiple of 16, 0 disables the LoRA-down).
  :param R_pad: Row stride of the LoRA-down output ``D`` (>= rank; columns past rank are zeroed).
  :param mode: ``"none"``, ``"layernorm"`` or ``"gelu"`` (the op producing the layer input).
  :param resid: Add ``in1`` to ``in0`` first and write the BF16 sum to ``hout``.
  :param smooth: Apply ``rcp.approx(smooth)`` (fp32 ``[K]``, see :func:`.svdq_quant.rcp_smooth`).
  :param eps: LayerNorm epsilon.
  :param rows: Rows per CTA (default :func:`default_rows`).
  :returns: ``prim_func(in0, in1, hout, gamma, beta, rsmooth, pdT, q, qs, d)`` taking raw
    pointers (unused ones may be 0).
  """

  import tilelang.language as T

  assert supports(M, K, rank, mode), (M, K, rank, mode)
  assert not resid or mode == "layernorm", "the residual add is fused into the layernorm mode"
  rows = rows or default_rows(M)
  assert 1 <= rows <= MAX_ROWS, rows
  RD = max(R_pad, 64)
  KP, smem = _plan(K, rank, mode, smooth)
  m_pad = ceil_div(M, 128) * 128
  grid = ceil_div(M, rows)
  fn = (f"svdq_tl_rowquant<{M}, {K}, {KP}, {rows}, {rank}, {RD}, {n_groups(rank)}, {MODES[mode]}, "
        f"{'true' if resid else 'false'}, {'true' if smooth else 'false'}>")
  bf16, f32, u8 = T.bfloat16, T.float32, T.uint8
  R16 = max(rank, 16)

  @T.prim_func
  def rowquant_w4a4(in0_ptr: T.ptr, in1_ptr: T.ptr, hout_ptr: T.ptr, g_ptr: T.ptr, b_ptr: T.ptr,
                    rs_ptr: T.ptr, pd_ptr: T.ptr, q_ptr: T.ptr, qs_ptr: T.ptr, d_ptr: T.ptr):
    X0 = T.make_tensor(in0_ptr, (M, K), bf16)
    X1 = T.make_tensor(in1_ptr, (M, K), bf16)
    H = T.make_tensor(hout_ptr, (M, K), bf16)
    G = T.make_tensor(g_ptr, (K, ), bf16)
    B = T.make_tensor(b_ptr, (K, ), bf16)
    RS = T.make_tensor(rs_ptr, (K, ), f32)
    PD = T.make_tensor(pd_ptr, (R16, K), bf16)
    Q = T.make_tensor(q_ptr, (m_pad * K // 2, ), u8)
    QS = T.make_tensor(qs_ptr, (m_pad * K // 16, ), u8)
    D = T.make_tensor(d_ptr, (M, RD), bf16)
    with T.Kernel(grid, threads=32 * _NW):
      T.import_source(QUANT_HELPERS + ROWQUANT_SRC)
      S = T.alloc_shared((smem, ), u8)
      T.call_extern("handle", fn, T.address_of(X0[0, 0]), T.address_of(X1[0, 0]),
                    T.address_of(H[0, 0]), T.address_of(G[0]), T.address_of(B[0]), T.float32(eps),
                    T.address_of(RS[0]), T.address_of(PD[0, 0]), T.address_of(Q[0]),
                    T.address_of(QS[0]), T.address_of(D[0, 0]), T.address_of(S[0]))

  return rowquant_w4a4


@cached_builder
def rowquant_w4a4(M: int,
                  K: int,
                  rank: int,
                  R_pad: int,
                  mode: str = "none",
                  resid: bool = False,
                  smooth: bool = True,
                  eps: float = 1e-6,
                  rows: int | None = None) -> TLKernel:
  """Compiled producer: ``k(in0, in1, hout, gamma, beta, rsmooth, pdT, q, qs, d, stream=s)``."""

  rows = rows or default_rows(M)
  f = make_rowquant_w4a4(M,
                         K,
                         rank,
                         R_pad,
                         mode=mode,
                         resid=resid,
                         smooth=smooth,
                         eps=eps,
                         rows=rows)
  name = (f"svdq_tl_rowquant_{M}x{K}_r{rank}of{R_pad}_{mode}{'_res' if resid else ''}"
          f"{'_sm' if smooth else ''}_e{eps:g}_rows{rows}")
  return compile_prim(f, name, meta=dict(M=M, K=K, rank=rank, mode=mode, rows=rows))


__all__ = ["make_rowquant_w4a4", "rowquant_w4a4", "supports", "default_rows", "MODES", "MAX_ROWS"]
