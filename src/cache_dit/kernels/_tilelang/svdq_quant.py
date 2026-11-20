"""TileLang activation producer for SVDQuant W4A4 (NVFP4 / INT4), tcgen05 LoRA-down fused.

One kernel reads the activation ``x [M, K]`` exactly once and emits everything the GEMM needs:

* 4-bit codes ``uint8 [M, K / 2]`` (row-major, low nibble = even k);
* NVFP4: UE4M3 block scales (16 K) in CUTLASS 128x4 atoms; INT4: group scales (64 K) in the model
  dtype, ``[K / 64, ceil(M / 128) * 128]`` (group-major);
* the LoRA-down term ``D = x @ proj_down`` (raw, unsmoothed x; FP32 accumulation in TMEM) as
  ``[M, R_pad]`` 16-bit rows, i.e. directly the GEMM's TMA input.

Roles (one CTA per 128-row tile): warp 0 streams stages of two adjacent 64-column SWIZZLE_128B
sub-tiles of ``x`` (plus ``rcp(smooth)`` and ``proj_down^T``) with TMA; warp 1 issues ``tcgen05.mma
kind::f16`` (x sub-tile @ proj_down^T sub-tile) into a TMEM accumulator; 8 warps per sub-tile (a
thread pair per row) read their half row of the swizzled stage from shared memory, apply the
smoothing and quantize (bit-exact with the native/CuTe producers) and store codes and scales
straight to global memory. Thor's DRAM (~250 GB/s) is the bound, so the
kernel's job is to keep enough TMA bytes in flight and never touch ``x`` twice.
"""

from __future__ import annotations

from ._compile import TLKernel, cached_builder, compile_prim
from ._layouts import ceil_div
from ._ptx import QUANT_HELPERS, ROW_QUANT_HELPERS


def make_quantize_w4a4(M: int,
                       K: int,
                       rank: int,
                       R_pad: int,
                       *,
                       fp4: bool,
                       dtype: str = "bfloat16",
                       smooth: bool = True,
                       act_unsigned: bool = False,
                       num_stages: int = 4,
                       sub_tiles: int = 2,
                       x_evict_first: bool = True,
                       staged_store: bool = True):
  """Build the activation producer PrimFunc.

  :param M: Rows (tokens), any value.
  :param K: Input features (multiple of 64).
  :param rank: LoRA rank (multiple of 16, 0 disables the LoRA-down MMA).
  :param R_pad: Row stride (elements) of the LoRA-down output (multiple of 64, >= rank).
  :param fp4: NVFP4 (16-element UE4M3 blocks) or INT4 (64-element groups).
  :param dtype: ``"bfloat16"`` or ``"float16"`` activation/scale dtype (NVFP4: bfloat16 only).
  :param smooth: Whether smoothing is applied; the kernel then takes ``rcp.approx(smooth)`` as an
    fp32 ``[K]`` vector (see :func:`rcp_smooth`), which is bit-identical to the producers'
    ``__fdividef(x, smooth)``.
  :param act_unsigned: INT4 only: unsigned 4-bit activations (scale = amax / 15).
  :param num_stages: TMA pipeline depth.
  :param sub_tiles: 64-column (128 B-row, SWIZZLE_128B) sub-tiles loaded per stage. Adjacent boxes
    of the same rows make every DRAM row segment 128 * sub_tiles bytes long: on Thor's LPDDR5X a
    single 128 B-per-row box streams at ~150 GB/s, two adjacent boxes at ~205 GB/s.
  :param x_evict_first: TMA-load ``x`` (read exactly once) with the L2 ``evict_first`` policy so the
    stream does not evict the partially written code / scale lines before they are complete.
  :param staged_store: Stage the codes (128 B-row SWIZZLE_128B tiles) and scales of two stages in
    shared memory and write them with full-line TMA stores; scattered 16 B / 4 B global stores
    otherwise contend with the input stream on LPDDR5X. Requires ``sub_tiles == 2`` and an even
    number of stages along K (falls back to direct stores otherwise).
  :returns: ``prim_func(x, rsmooth, pdT, q, qs, d)`` taking raw pointers.
  """

  import tilelang.language as T
  from tilelang.layout import make_tcgen05mma_swizzled_layout as _sw

  assert K % 64 == 0, K
  if rank:
    assert rank % 16 == 0 and rank <= R_pad and R_pad % 64 == 0, (rank, R_pad)
  assert dtype in ("bfloat16", "float16"), dtype
  assert not (fp4 and dtype != "bfloat16"), "NVFP4 producer is BF16 only"
  assert sub_tiles in (1, 2), sub_tiles
  while (K // 64) % sub_tiles:
    sub_tiles //= 2
  BM, BK, NS = 128, 64, sub_tiles
  # Shared-memory budget: keep the deepest pipeline that fits (x and proj_down^T sub-tiles).
  stage_bytes = NS * BM * BK * 2 + NS * BK * 4 + (NS * rank * BK * 2 if rank else 0)
  KS_ = K // (BK * NS)
  staging_bytes = (2 * BM * 128 + 2 * 4 * 128 * 4) if (staged_store and NS == 2 and KS_ % 2 == 0) else 0
  S = max(2, min(num_stages, (200 * 1024 - staging_bytes) // stage_bytes))
  DC = min(rank, 32) if rank else 0  # TMEM -> register drain chunk of the LoRA-down accumulator
  NQ = 256 * NS  # quantizer threads: a thread pair per (row, 64-column sub-tile)
  KS = K // (BK * NS)
  m_blocks = ceil_div(M, BM)
  KA = K // 64
  dt = T.bfloat16 if dtype == "bfloat16" else T.float16
  f32, u8, u32 = T.float32, T.uint8, T.uint32
  smooth_flag = "true" if smooth else "false"
  is_bf16 = "true" if dtype == "bfloat16" else "false"
  uflag = "true" if act_unsigned else "false"
  has_lora = rank > 0
  M_pad = m_blocks * BM
  x_evict = "evict_first" if x_evict_first else None
  staged = staged_store and NS == 2 and KS % 2 == 0
  QBAR = 10  # named barrier of the quantizer threads

  @T.prim_func
  def quantize_w4a4(x_ptr: T.ptr, rs_ptr: T.ptr, pd_ptr: T.ptr, q_ptr: T.ptr, qs_ptr: T.ptr,
                    d_ptr: T.ptr):
    X = T.make_tensor(x_ptr, (M, K), dt)
    RS = T.make_tensor(rs_ptr, (K,), f32)
    PD = T.make_tensor(pd_ptr, (max(rank, 16), K), dt)
    Q = T.make_tensor(q_ptr, (M, K // 2), u8)
    if fp4:
      QS = T.make_tensor(qs_ptr, (m_blocks * KA, 128), u32)  # one 512 B atom per row
    else:
      QS = T.make_tensor(qs_ptr, (K // 64, M_pad), dt)
    D = T.make_tensor(d_ptr, (M, max(R_pad, 64)), dt)

    with T.Kernel(m_blocks, threads=128 + NQ) as bx:
      T.import_source(QUANT_HELPERS + ROW_QUANT_HELPERS)
      X_s = T.alloc_shared((S * NS, BM, BK), dt)
      RS_s = T.alloc_shared((S, NS * BK), f32)
      if has_lora:
        P_s = T.alloc_shared((S * NS, rank, BK), dt)
        T.annotate_layout({X_s: _sw(X_s, k_major=True), P_s: _sw(P_s, k_major=True)})
        D_tmem = T.alloc_tmem([BM, rank], f32)
        D_local = T.alloc_fragment((BM, DC), f32)
        D_cast = T.alloc_fragment((BM, DC), dt)
        mma_done = T.alloc_barrier([1] * S)
        d_full = T.alloc_barrier([1])
      else:
        T.annotate_layout({X_s: _sw(X_s, k_major=True)})
      loaded = T.alloc_barrier([32] * S)
      quant_done = T.alloc_barrier([NQ] * S)
      if staged:
        Qs = T.alloc_shared((2, BM, 128), u8)
        T.annotate_layout({Qs: _sw(Qs, k_major=True)})
        if fp4:
          SFs = T.alloc_shared((2, 4, 128), u32)
        else:
          SFs = T.alloc_shared((2, 4, 128), dt)

      tx = T.get_thread_binding()
      m0 = bx * BM
      if tx < 32:
        for k in T.serial(KS):
          s = k % S
          par = ((k // S) & 1) ^ 1
          T.mbarrier_wait_parity(quant_done[s], par)
          if has_lora:
            T.mbarrier_wait_parity(mma_done[s], par)
          for j in T.unroll(NS):
            c0 = (k * NS + j) * BK
            T.tma_copy(X[m0:m0 + BM, c0:c0 + BK],
                       X_s[s * NS + j, :, :],
                       barrier=loaded[s],
                       eviction_policy=x_evict)
          if smooth:
            T.tma_copy(RS[k * NS * BK:(k + 1) * NS * BK], RS_s[s, :], barrier=loaded[s])
          if has_lora:
            for j in T.unroll(NS):
              c0 = (k * NS + j) * BK
              T.tma_copy(PD[0:rank, c0:c0 + BK], P_s[s * NS + j, :, :], barrier=loaded[s])
          T.mbarrier_arrive(loaded[s])
      elif tx < 64:
        if has_lora:
          for k in T.serial(KS):
            s = k % S
            T.mbarrier_wait_parity(loaded[s], (k // S) & 1)
            T.tcgen05_after_thread_sync()
            for j in T.unroll(NS):
              if j == NS - 1:
                T.tcgen05_gemm(X_s[s * NS + j, :, :],
                               P_s[s * NS + j, :, :],
                               D_tmem,
                               transpose_B=True,
                               mbar=mma_done[s],
                               clear_accum=(k == 0) and (j == 0))
              else:
                T.tcgen05_gemm(X_s[s * NS + j, :, :],
                               P_s[s * NS + j, :, :],
                               D_tmem,
                               transpose_B=True,
                               mbar=None,
                               clear_accum=(k == 0) and (j == 0))
          T.tcgen05_mma_arrive(d_full)
      elif tx >= 128:
        q = tx - 128
        j = q // 256  # sub-tile of this thread
        r = (q % 256) // 2
        row = m0 + r
        live = T.if_then_else(row < M, 1, 0)
        for k in T.serial(KS):
          s = k % S
          T.mbarrier_wait_parity(loaded[s], (k // S) & 1)
          kb = k * NS + j  # global 64-column block
          if staged:
            b = (k // 2) % 2
            cp = (k % 2) * 2 + j  # 64-column block inside the 2-stage staging group
            if fp4:
              T.call_extern("handle", f"svdq_tl_nvfp4_half32_st<{smooth_flag}>",
                            T.address_of(X_s[s * NS + j, 0, 0]), T.address_of(RS_s[s, j * BK]), r,
                            T.address_of(Qs[b, 0, 0]), cp,
                            T.address_of(SFs[b, cp, (r % 32) * 4 + r // 32]))
            else:
              T.call_extern("handle", f"svdq_tl_int4_half32_st<{is_bf16}, {smooth_flag}, {uflag}>",
                            T.address_of(X_s[s * NS + j, 0, 0]), T.address_of(RS_s[s, j * BK]), r,
                            T.address_of(Qs[b, 0, 0]), cp, T.address_of(SFs[b, cp, r]))
          elif fp4:
            T.call_extern("handle", f"svdq_tl_nvfp4_half32<{smooth_flag}>",
                          T.address_of(X_s[s * NS + j, 0, 0]), T.address_of(RS_s[s, j * BK]), r,
                          T.address_of(Q[T.min(row, M - 1), kb * (BK // 2)]),
                          T.address_of(QS[bx * KA + kb, (r % 32) * 4 + r // 32]), live)
          else:
            T.call_extern("handle", f"svdq_tl_int4_half32<{is_bf16}, {smooth_flag}, {uflag}>",
                          T.address_of(X_s[s * NS + j, 0, 0]), T.address_of(RS_s[s, j * BK]), r,
                          T.address_of(Q[T.min(row, M - 1), kb * (BK // 2)]),
                          T.address_of(QS[kb, m0 + r]), live)
          T.mbarrier_arrive(quant_done[s])
          if staged:
            if k % 2 == 1:
              g = k // 2
              # All quantizer threads finished writing staging buffer b; one elected thread
              # TMA-stores the 128 x 128 B code tile and the 4 scale rows (full lines), then
              # waits until the stores issued for the *other* buffer have read their source.
              T.sync_threads(QBAR, NQ)
              T.tma_copy(Qs[b, :, :], Q[m0:m0 + BM, g * 128:(g + 1) * 128])
              if fp4:
                T.tma_copy(SFs[b, :, :], QS[bx * KA + g * 4:bx * KA + g * 4 + 4, 0:128])
              else:
                T.tma_copy(SFs[b, :, :], QS[g * 4:g * 4 + 4, m0:m0 + BM])
              T.tma_store_wait(2)
              T.sync_threads(QBAR, NQ)
        if staged:
          T.tma_store_wait(0)
        if has_lora:
          if q < BM:
            T.mbarrier_wait_parity(d_full, 0)
            T.tcgen05_after_thread_sync()
      if has_lora:
        if tx >= 128 and tx < 256:
          for c in T.unroll(rank // DC):
            T.copy(D_tmem[:, c * DC:(c + 1) * DC], D_local)
            T.copy(D_local, D_cast)
            T.copy(D_cast, D[m0:m0 + BM, c * DC:(c + 1) * DC])

  return quantize_w4a4


def make_rcp_smooth(K: int, dtype: str = "bfloat16"):
  """``rs[i] = rcp.approx.ftz(smooth[i])`` (fp32), the producers' smoothing divisor in FMUL form."""

  import tilelang.language as T

  dt = T.bfloat16 if dtype == "bfloat16" else T.float16
  is_bf16 = "true" if dtype == "bfloat16" else "false"

  @T.prim_func
  def rcp_smooth(s_ptr: T.ptr, rs_ptr: T.ptr):
    Sm = T.make_tensor(s_ptr, (K,), dt)
    RS = T.make_tensor(rs_ptr, (K,), T.float32)
    with T.Kernel(ceil_div(K, 256), threads=256) as bx:
      T.import_source(QUANT_HELPERS + ROW_QUANT_HELPERS)
      tx = T.get_thread_binding()
      i = bx * 256 + tx
      if i < K:
        RS[i] = T.call_extern("float32", f"svdq_tl_rcp_smooth<{is_bf16}>", T.address_of(Sm[0]), i)

  return rcp_smooth


@cached_builder
def rcp_smooth(K: int, dtype: str = "bfloat16") -> TLKernel:
  """Compiled ``k(smooth, rsmooth, stream=s)`` (one-time, at weight-pack time)."""

  return compile_prim(make_rcp_smooth(K, dtype), f"svdq_tl_rcp_smooth_{K}_{dtype}")


@cached_builder
def quantize_w4a4(M: int,
                  K: int,
                  rank: int,
                  R_pad: int,
                  fp4: bool,
                  dtype: str = "bfloat16",
                  smooth: bool = True,
                  act_unsigned: bool = False,
                  num_stages: int = 4,
                  sub_tiles: int = 2,
                  x_evict_first: bool = True,
                  staged_store: bool = True) -> TLKernel:
  """Compiled activation producer: ``k(x, rsmooth, pdT, q, qs, d, stream=s)``."""

  f = make_quantize_w4a4(M,
                         K,
                         rank,
                         R_pad,
                         fp4=fp4,
                         dtype=dtype,
                         smooth=smooth,
                         act_unsigned=act_unsigned,
                         num_stages=num_stages,
                         sub_tiles=sub_tiles,
                         x_evict_first=x_evict_first,
                         staged_store=staged_store)
  name = (f"svdq_tl_quant_{'fp4' if fp4 else 'int4'}_{M}x{K}_r{rank}of{R_pad}_{dtype}"
          f"{'_sm' if smooth else ''}{'_u' if act_unsigned else ''}_s{num_stages}_n{sub_tiles}{'_xef' if x_evict_first else ''}"
          f"{'_st' if staged_store else ''}")
  return compile_prim(f, name, meta=dict(M=M, K=K, rank=rank, fp4=fp4))


__all__ = ["make_quantize_w4a4", "quantize_w4a4", "make_rcp_smooth", "rcp_smooth"]
