"""TileLang NVFP4 activation producer for SVDQuant W4A4 (tcgen05 LoRA-down fused), tuned for Thor.

One persistent kernel reads the activation ``x [M, K]`` exactly once and emits everything the
GEMM needs:

* E2M1 codes: the *tiled* layout of :func:`~cache_dit.kernels._tilelang._layouts.tile_codes`
  (one contiguous 16 KB chunk per 128 rows x 256 K, exactly the GEMM's TMA box) when
  ``K % 256 == 0``, else row-major ``uint8 [M, K / 2]``;
* UE4M3 block scales (16 K) in CUTLASS 128x4 atoms (one 512 B atom per 128 rows x 64 K);
* the LoRA-down term ``D = x @ proj_down`` (raw x; FP32 accumulation in TMEM, rounded once to
  BF16) as ``[M, R_pad]`` rows, i.e. directly the GEMM's TMA input.

Work split (Thor's 20 SMs must all stream; ``ceil(M / 128)`` row blocks rarely divide them): the
``ceil(M / 128) x ceil(K / 256)`` units of 128 rows x 256 columns are cut into ``P`` contiguous,
equally sized ranges, one per persistent CTA. A row block whose units span several CTAs gets its
LoRA-down partial sums reduced deterministically by the last CTA to finish it (FP32 partials in a
small scratch, a per-block arrival counter that the last arriver resets).

A unit is streamed in 1, 2 or 4 pipeline stages (256, 128 or 64 columns: the largest that leaves
two stages of ``x`` and ``proj_down^T`` in shared memory). Roles of one CTA (512 threads): warp 0
issues the TMA loads (128 x 64 BF16 SWIZZLE_128B boxes of ``x``, the ``rcp(smooth)`` slice and the
``proj_down^T`` boxes); warp 1 issues the ``tcgen05.mma kind::f16`` LoRA-down MMAs into a
double-buffered TMEM accumulator; 8 quantizer warps (a thread per (row, 64-column half)) read their
half row with ``ld.shared``, smooth, quantize (bit-exact with the native/CuTe producers) and write
codes and scale words into a staging tile that one thread stores per unit with two full-line TMA
stores (16 KB codes + 2 KB atoms); 4 drain warps reduce and write ``D`` once a row block is done.
"""

from __future__ import annotations

import functools

import torch

from ._compile import TLKernel, cached_builder, compile_prim, num_sms
from ._layouts import ceil_div
from ._ptx import QUANT_HELPERS

_DRAIN_BAR = 11  # named barrier of the drain warpgroup
_QUANT_BAR = 12  # named barrier of the quantizer warps
_SMEM_BUDGET = 212 * 1024
_UNIT_K = 256  # columns per work unit (= one staged code / scale store)
_STAGING_BYTES = 2 * (128 * 128 + 4 * 128 * 4)  # double-buffered code + scale staging tiles


def _stage_bytes(stage_k: int, rank: int) -> int:
  return 128 * stage_k * 2 + stage_k * 4 + rank * stage_k * 2


def stage_k_for(rank: int, stage_k: int = 256) -> int:
  """Largest pipeline-stage width <= ``stage_k`` with two stages + staging in shared memory."""

  while stage_k > 64 and 2 * _stage_bytes(stage_k, rank) + _STAGING_BYTES > _SMEM_BUDGET:
    stage_k //= 2
  return stage_k


def emits_tiled_codes(k: int) -> bool:
  """Whether the producer writes the tiled code layout for ``K = k`` (else row-major)."""

  return k % _UNIT_K == 0


def unit_partition(m: int, k: int, workers: int) -> tuple[int, int, int]:
  """``(units, units_per_row_block, max_contributors)`` of the producer's work split."""

  ku = ceil_div(k, _UNIT_K)
  units = ceil_div(m, 128) * ku
  p = min(workers, units)
  owner = lambda u: ((u + 1) * p - 1) // units  # noqa: E731
  maxc = 1
  for rb in range(ceil_div(m, 128)):
    maxc = max(maxc, owner(rb * ku + ku - 1) - owner(rb * ku) + 1)
  return units, ku, maxc


def make_quantize_w4a4(M: int,
                       K: int,
                       rank: int,
                       R_pad: int,
                       *,
                       smooth: bool = True,
                       num_stages: int = 4,
                       stage_k: int = 256,
                       workers: int | None = None,
                       x_policy: str | None = None,
                       q_policy: str | None = None,
                       maxc: int = 1,
                       _debug: int = 0):
  """Build the activation producer PrimFunc.

  :param M: Rows (tokens), any value.
  :param K: Input features (multiple of 64).
  :param rank: LoRA rank (multiple of 16, 0 disables the LoRA-down MMA).
  :param R_pad: Row stride (elements) of the LoRA-down output (multiple of 64, >= rank).
  :param smooth: Whether smoothing is applied; the kernel then takes ``rcp.approx(smooth)`` as an
    fp32 ``[K]`` vector (see :func:`rcp_smooth`), bit-identical to ``__fdividef(x, smooth)``.
  :param num_stages: TMA pipeline depth (capped by shared memory).
  :param stage_k: Columns per pipeline stage (256, 128 or 64; reduced automatically until two
    stages fit, see :func:`stage_k_for`).
  :param workers: Persistent CTAs (default: number of SMs).
  :param x_policy: L2 policy of the ``x`` stream (read exactly once).
  :param q_policy: L2 policy of the code / scale stores (the GEMM reads them next).
  :param maxc: Max CTAs sharing one row block (sizes the partial-sum scratch).
  :param _debug: Timing experiments only (results are wrong): bit 0 skips the quantization math,
    bit 1 skips the code / scale stores.
  :returns: ``prim_func(x, rsmooth, pdT, q, qs, d, part, cnt)`` taking raw pointers.
  """

  import tilelang.language as T
  from tilelang.layout import make_tcgen05mma_swizzled_layout as _sw

  assert K % 64 == 0, K
  if rank:
    assert rank % 16 == 0 and rank <= R_pad and R_pad % 64 == 0 and rank <= 256, (rank, R_pad)
  BM = 128
  SK = stage_k_for(rank, stage_k)
  NH = SK // 64  # 64-column halves (TMA boxes) per stage
  SPU = _UNIT_K // SK  # stages per unit
  HPU = _UNIT_K // 64  # halves per unit
  KU = ceil_div(K, _UNIT_K)
  m_blocks = ceil_div(M, BM)
  U = m_blocks * KU
  P = min(workers or num_sms(), U)
  KA = K // 64
  has_lora = rank > 0
  RD = max(R_pad, 64)
  tiled = emits_tiled_codes(K)  # tiled codes always go through the staging tile
  stage_bytes = _stage_bytes(SK, rank)
  staging = _STAGING_BYTES if tiled else 0
  S = min(num_stages, (_SMEM_BUDGET - staging) // stage_bytes)
  assert S >= 2, (S, stage_bytes)
  NQW = 8  # quantizer warps
  THREADS = 128 + 32 * NQW + (128 if has_lora else 0)
  DRAIN0 = 128 + 32 * NQW
  sm = "true" if smooth else "false"
  bf16, f32, u8, u32, i32 = T.bfloat16, T.float32, T.uint8, T.uint32, T.int32

  def owner(u):
    return ((u + 1) * P - 1) // U

  @T.prim_func
  def quantize_w4a4(x_ptr: T.ptr, rs_ptr: T.ptr, pd_ptr: T.ptr, q_ptr: T.ptr, qs_ptr: T.ptr,
                    d_ptr: T.ptr, part_ptr: T.ptr, cnt_ptr: T.ptr):
    X = T.make_tensor(x_ptr, (M, K), bf16)
    RS = T.make_tensor(rs_ptr, (K, ), f32)
    PD = T.make_tensor(pd_ptr, (max(rank, 16), K), bf16)
    if tiled:
      Q = T.make_tensor(q_ptr, (m_blocks * KU * BM, 128), u8)
    else:
      Q = T.make_tensor(q_ptr, (M, K // 2), u8)
    QS = T.make_tensor(qs_ptr, (m_blocks * KA, 128), u32)
    D = T.make_tensor(d_ptr, (M, RD), bf16)
    PART = T.make_tensor(part_ptr, (m_blocks * maxc * BM * max(rank, 16), ), f32)
    CNT = T.make_tensor(cnt_ptr, (m_blocks, ), i32)

    with T.Kernel(P, threads=THREADS) as w:
      T.import_source(QUANT_HELPERS)
      X_s = T.alloc_shared((S * NH, BM, 64), bf16)
      RS_s = T.alloc_shared((S, SK), f32)
      loaded = T.alloc_barrier([32] * S)
      quant_done = T.alloc_barrier([NQW] * S)
      if has_lora:
        P_s = T.alloc_shared((S * NH, rank, 64), bf16)
        T.annotate_layout({X_s: _sw(X_s, k_major=True), P_s: _sw(P_s, k_major=True)})
        D_tmem = T.alloc_tmem([2, BM, rank], f32)
        mma_done = T.alloc_barrier([1] * S)
        seg_full = T.alloc_barrier([1, 1])
        seg_free = T.alloc_barrier([128, 128])
        flag = T.alloc_shared((1, ), i32)
      else:
        T.annotate_layout({X_s: _sw(X_s, k_major=True)})
      if tiled:
        Qs = T.alloc_shared((2, BM, 128), u8)
        SFs = T.alloc_shared((2, 4, 128), u32)
        T.annotate_layout({Qs: _sw(Qs, k_major=True)})

      u0 = (w * U) // P
      u1 = ((w + 1) * U) // P
      cnt = u1 - u0
      rb0 = u0 // KU
      tx = T.get_thread_binding()

      if tx < 32:
        for i in T.serial(cnt * SPU):
          s = i % S
          u = u0 + i // SPU
          rb = u // KU
          c0 = (u % KU) * _UNIT_K + (i % SPU) * SK  # first column of this stage
          T.mbarrier_wait_parity(quant_done[s], ((i // S) & 1) ^ 1)
          if has_lora:
            T.mbarrier_wait_parity(mma_done[s], ((i // S) & 1) ^ 1)
          for h in T.unroll(NH):
            T.tma_copy(X[rb * BM:(rb + 1) * BM, c0 + h * 64:c0 + (h + 1) * 64],
                       X_s[s * NH + h, :, :],
                       barrier=loaded[s],
                       eviction_policy=x_policy)
          if smooth:
            T.tma_copy(RS[c0:c0 + SK], RS_s[s, :], barrier=loaded[s])
          if has_lora:
            for h in T.unroll(NH):
              T.tma_copy(PD[0:rank, c0 + h * 64:c0 + (h + 1) * 64],
                         P_s[s * NH + h, :, :],
                         barrier=loaded[s])
          T.mbarrier_arrive(loaded[s])
      elif tx < 64:
        if has_lora:
          for i in T.serial(cnt * SPU):
            s = i % S
            u = u0 + i // SPU
            o = u // KU - rb0  # segment (row block) ordinal of this CTA
            slot = o % 2
            j = i % SPU
            first = T.if_then_else(j == 0,
                                   T.if_then_else(i == 0, 1, T.if_then_else(u % KU == 0, 1, 0)), 0)
            last = T.if_then_else(
              j == SPU - 1,
              T.if_then_else(i == cnt * SPU - 1, 1, T.if_then_else((u + 1) % KU == 0, 1, 0)), 0)
            T.mbarrier_wait_parity(loaded[s], (i // S) & 1)
            if first == 1:
              T.mbarrier_wait_parity(seg_free[slot], ((o // 2) & 1) ^ 1)
            T.tcgen05_after_thread_sync()
            for h in T.unroll(NH):
              if h == NH - 1:
                if h == 0:
                  T.tcgen05_gemm(X_s[s * NH + h, :, :],
                                 P_s[s * NH + h, :, :],
                                 D_tmem[slot, :, :],
                                 transpose_B=True,
                                 mbar=mma_done[s],
                                 clear_accum=first == 1)
                else:
                  T.tcgen05_gemm(X_s[s * NH + h, :, :],
                                 P_s[s * NH + h, :, :],
                                 D_tmem[slot, :, :],
                                 transpose_B=True,
                                 mbar=mma_done[s],
                                 clear_accum=False)
              else:
                if h == 0:
                  T.tcgen05_gemm(X_s[s * NH + h, :, :],
                                 P_s[s * NH + h, :, :],
                                 D_tmem[slot, :, :],
                                 transpose_B=True,
                                 mbar=None,
                                 clear_accum=first == 1)
                else:
                  T.tcgen05_gemm(X_s[s * NH + h, :, :],
                                 P_s[s * NH + h, :, :],
                                 D_tmem[slot, :, :],
                                 transpose_B=True,
                                 mbar=None,
                                 clear_accum=False)
            if last == 1:
              T.tcgen05_mma_arrive(seg_full[slot])
      elif tx >= 128 and tx < DRAIN0:
        q = tx - 128
        r = q % BM
        h0 = q // BM  # this thread converts halves h0, h0 + 2, ... of each stage
        for i in T.serial(cnt * SPU):
          s = i % S
          u = u0 + i // SPU
          rb = u // KU
          ku = u % KU
          j = i % SPU
          row = rb * BM + r
          T.mbarrier_wait_parity(loaded[s], (i // S) & 1)
          if tiled:
            b = (i // SPU) % 2
            for hh in T.unroll((NH + 1) // 2):
              h = h0 + 2 * hh
              if h < NH:
                if (_debug & 1) == 0:
                  T.call_extern("handle", f"svdq_tl_quant_row64_st<{sm}>",
                                T.address_of(X_s[s * NH + h, 0, 0]), T.address_of(RS_s[s, h * 64]),
                                r, j * NH + h, T.address_of(Qs[b, 0, 0]),
                                T.address_of(SFs[b, j * NH + h, (r % 32) * 4 + r // 32]),
                                T.if_then_else(row < M, 1, 0))
            T.call_extern("handle", "svdq_tl_warp_arrive", T.address_of(quant_done[s]))
            if j == SPU - 1:
              # Codes and scales of this unit are complete in staging buffer b: one thread stores
              # them as full lines, then waits until the store issued for the previous unit has
              # read buffer 1 - b, which the next unit overwrites.
              T.call_extern("handle", "svdq_tl_fence_async_smem")
              T.sync_threads(_QUANT_BAR, 32 * NQW)
              if (_debug & 2) == 0:
                T.tma_copy(Qs[b, :, :],
                           Q[(rb * KU + ku) * BM:(rb * KU + ku + 1) * BM, 0:128],
                           eviction_policy=q_policy)
                T.tma_copy(SFs[b, :, :],
                           QS[rb * KA + ku * 4:rb * KA + ku * 4 + 4, 0:128],
                           eviction_policy=q_policy)
                T.tma_store_wait(1)
              T.sync_threads(_QUANT_BAR, 32 * NQW)
          else:
            for hh in T.unroll((NH + 1) // 2):
              h = h0 + 2 * hh
              if h < NH:
                kb = ku * HPU + j * NH + h  # 64-K block of this half
                if _debug & 2:
                  store = 0
                else:
                  store = T.if_then_else(kb < KA, T.if_then_else(row < M, 3, 2), 0)
                if (_debug & 1) == 0:
                  T.call_extern(
                    "handle", f"svdq_tl_quant_row64<{sm}>", T.address_of(X_s[s * NH + h, 0, 0]),
                    T.address_of(RS_s[s, h * 64]), r,
                    T.address_of(Q[T.min(row, M - 1), T.min(kb, KA - 1) * 32]),
                    T.address_of(QS[T.min(rb * KA + kb, m_blocks * KA - 1),
                                    (r % 32) * 4 + r // 32]), store)
            T.call_extern("handle", "svdq_tl_warp_arrive", T.address_of(quant_done[s]))
        if tiled:
          if (_debug & 2) == 0:
            T.tma_store_wait(0)
      elif has_lora and tx >= DRAIN0:
        t = tx - DRAIN0
        nseg = T.if_then_else(cnt > 0, (u1 - 1) // KU - rb0 + 1, 0)
        for o in T.serial(nseg):
          rb = rb0 + o
          slot = o % 2
          c0 = owner(rb * KU)
          c1 = owner(rb * KU + KU - 1)
          row = rb * BM + t
          T.mbarrier_wait_parity(seg_full[slot], (o // 2) & 1)
          T.tcgen05_after_thread_sync()
          T.call_extern("handle", f"svdq_tl_lora_finish<{rank}, {RD}>", D_tmem.data, slot * rank,
                        w - c0, c1 - c0 + 1, T.if_then_else(row < M, 1, 0),
                        T.address_of(D[T.min(row, M - 1), 0]),
                        T.address_of(PART[rb * maxc * BM * rank]), BM * rank, T.address_of(CNT[rb]),
                        T.address_of(flag[0]), _DRAIN_BAR)
          T.tcgen05_before_thread_sync()
          T.mbarrier_arrive(seg_free[slot])

  return quantize_w4a4


def make_rcp_smooth(K: int):
  """``rs[i] = rcp.approx.ftz(smooth[i])`` (fp32), the producers' smoothing divisor in FMUL form."""

  import tilelang.language as T

  @T.prim_func
  def rcp_smooth(s_ptr: T.ptr, rs_ptr: T.ptr):
    Sm = T.make_tensor(s_ptr, (K, ), T.bfloat16)
    RS = T.make_tensor(rs_ptr, (K, ), T.float32)
    with T.Kernel(ceil_div(K, 256), threads=256) as bx:
      T.import_source(QUANT_HELPERS)
      tx = T.get_thread_binding()
      i = bx * 256 + tx
      if i < K:
        RS[i] = T.call_extern("float32", "svdq_tl_rcp_smooth", T.address_of(Sm[0]), i)

  return rcp_smooth


@cached_builder
def rcp_smooth(K: int) -> TLKernel:
  """Compiled ``k(smooth, rsmooth, stream=s)`` (one-time, at weight-pack time)."""

  return compile_prim(make_rcp_smooth(K), f"svdq_tl_rcp_smooth_{K}")


@cached_builder
def quantize_w4a4(M: int,
                  K: int,
                  rank: int,
                  R_pad: int,
                  smooth: bool = True,
                  num_stages: int = 4,
                  stage_k: int = 256,
                  workers: int | None = None,
                  x_policy: str | None = None,
                  q_policy: str | None = None,
                  _debug: int = 0) -> TLKernel:
  """Compiled activation producer: ``k(x, rsmooth, pdT, q, qs, d, part, cnt, stream=s)``."""

  _, _, maxc = unit_partition(M, K, workers or num_sms())
  f = make_quantize_w4a4(M,
                         K,
                         rank,
                         R_pad,
                         smooth=smooth,
                         num_stages=num_stages,
                         stage_k=stage_k,
                         workers=workers,
                         x_policy=x_policy,
                         q_policy=q_policy,
                         maxc=maxc,
                         _debug=_debug)
  pols = {None: "x", "evict_first": "f", "evict_last": "l"}
  name = (f"svdq_tl_quant_fp4_{M}x{K}_r{rank}of{R_pad}{'_sm' if smooth else ''}_s{num_stages}"
          f"_k{stage_k_for(rank, stage_k)}_p{pols[x_policy]}{pols[q_policy]}"
          f"{f'_w{workers}' if workers else ''}"
          f"{f'_dbg{_debug}' if _debug else ''}")
  return compile_prim(f, name, meta=dict(M=M, K=K, rank=rank, maxc=maxc))


@functools.lru_cache(maxsize=None)
def _scratch_cached(m: int, k: int, rank: int, workers: int, device: str):
  _, _, maxc = unit_partition(m, k, workers)
  m_blocks = ceil_div(m, 128)
  part = torch.empty(max(m_blocks * maxc * 128 * max(rank, 16), 4),
                     dtype=torch.float32,
                     device=device)
  cnt = torch.zeros(m_blocks, dtype=torch.int32, device=device)
  return part, cnt


def quant_scratch(m: int, k: int, rank: int, workers: int | None,
                  device) -> tuple[torch.Tensor, torch.Tensor]:
  """Persistent LoRA-down reduction scratch of one producer shape: ``(fp32 partials, counters)``.

  The counters start at zero and every launch leaves them at zero (the last arriver of a row
  block resets its counter), so the scratch is allocated once per (shape, device) and reused.
  Launches that share a scratch must be stream-ordered.
  """

  return _scratch_cached(m, k, rank, workers or num_sms(), str(torch.device(device)))


__all__ = [
  "make_quantize_w4a4", "quantize_w4a4", "make_rcp_smooth", "rcp_smooth", "unit_partition",
  "quant_scratch", "emits_tiled_codes", "stage_k_for"
]
