"""TileLang INT4 SVDQuant W4A4 GEMM for Blackwell tcgen05 (tuned for Jetson Thor, sm_110a).

tcgen05 has no 4-bit integer MMA kind, and the native ``mma.sync ... s4`` path runs at ~3 TOPS on
Thor. This kernel dequantizes in shared memory and runs the tensor cores at the 16-bit rate:

  out[M, N] = dtype( sum_g (sa[m, g] * A_q[m, g]) @ (sw[n, g] * W_q[n, g])^T + D @ L1^T + bias )

* ``A_q`` / ``W_q``: two's-complement nibbles ``uint8 [rows, K / 2]``; ``sa`` / ``sw``: per-64-K group
  scales in the model dtype, ``[K / 64, rows]`` (group-major);
* the 16-bit operand ``q * s`` is formed with one rounding (exact nibble conversion via the
  ``0x6400`` / ``0x4300`` magic numbers), accumulation is FP32 in TMEM (the native kernel
  accumulates the per-group partial sums in half precision);
* LoRA-up ``D @ L1^T`` is issued as extra ``kind::f16`` stages straight from the TMA ring.

Roles (persistent): warp 0 TMA producer (int4 codes + scales, or LoRA chunks); warp 1 tcgen05
issuer; 8 (or 16) dequantizer warps convert one 64-K group at a time into a double-buffered
SWIZZLE_128B 16-bit operand tile pair; 4 epilogue warps (TMEM -> registers -> bias -> global).
"""

from __future__ import annotations

from ._compile import TLKernel, cached_builder, compile_prim, num_sms
from ._layouts import ceil_div
from ._ptx import DEQUANT_HELPERS, MMA_HELPERS, f16_instr_desc


def make_gemm_w4a4_int4(M: int,
                        N: int,
                        K: int,
                        R: int,
                        *,
                        rank: int | None = None,
                        has_bias: bool,
                        dtype: str = "bfloat16",
                        act_unsigned: bool = False,
                        block_N: int = 128,
                        num_stages: int = 4,
                        group_size: int = 2,
                        column_major: bool = False,
                        workers: int | None = None,
                        dq_threads: int = 256,
                        _debug: int = 0):
  """Build the INT4 GEMM PrimFunc: ``prim_func(a, as, w, ws, la, lu, bias, c)`` (raw pointers).

  ``dq_threads``: 256 (a thread pair per row converts its A and its W half rows) or 512 (separate
  A / W threads). ``_debug`` (timing only, wrong results): bit 0 skips the dequantization math,
  bit 1 skips the MMAs.
  """

  import tilelang.language as T
  from tilelang.layout import make_tcgen05mma_swizzled_layout as _sw

  assert N % 128 == 0 and K % 64 == 0 and R % 64 == 0, (N, K, R)
  rank = R if rank is None else rank
  assert block_N in (128, 256), block_N
  BM, BN, BKB, S = 128, block_N, 128, num_stages
  NG = K // 64  # 64-K groups per tile
  KB = ceil_div(NG, 4)  # int4 TMA stages (4 groups = 128 B per row each)
  NL = R // 64
  NSTEP = KB + NL
  NBUF = 2 if BN == 128 else 1  # TMEM accumulators (512 columns: 2 x 128 or 1 x 256)
  NDQ = 2 * (BM + BN)  # dequantizer threads: a thread pair per row of A and of W
  NDQW = NDQ // 32  # dequantizer warps (deq_full arrival count)
  THREADS = 128 + NDQ + 128
  assert THREADS <= 1024, THREADS
  SUB = 64 if THREADS <= 640 else 32  # epilogue TMEM drain width (register budget per thread)
  m_blocks = ceil_div(M, BM)
  n_blocks = ceil_div(N, BN)
  M_pad = m_blocks * BM
  LRB = 2 * R if R > 0 else 128
  workers = workers or num_sms()
  is_bf16 = dtype == "bfloat16"
  dt = T.bfloat16 if is_bf16 else T.float16
  idesc = f16_instr_desc(BM, BN, dtype)
  f32, u8, i32 = T.float32, T.uint8, T.int32
  bf = "true" if is_bf16 else "false"
  a_signed = "false" if act_unsigned else "true"

  def scheduler():
    return T.PersistentTileScheduler(m_blocks,
                                     n_blocks,
                                     num_workers=workers,
                                     swizzle_size=group_size,
                                     column_major=column_major)

  @T.macro
  def producer(A, AS, W, WS, LA, LU, A_s, W_s, AS_s, WS_s, loaded, consumed_dq, consumed_mma, wid):
    sched = scheduler()
    sched.init(wid)
    while sched.valid():
      bx, by = sched.m_idx, sched.n_idx
      for kk in T.serial(NSTEP):
        phase = sched.current_iter * NSTEP + kk
        s = phase % S
        par = ((phase // S) & 1) ^ 1
        # Both release barriers advance exactly once per use of a stage (the dequantizers arrive
        # on every stage, the MMA warp commits on every stage), so they stay in phase lockstep.
        T.mbarrier_wait_parity(consumed_dq[s], par)
        T.mbarrier_wait_parity(consumed_mma[s], par)
        if kk < KB:
          T.tma_copy(A[bx * BM:(bx + 1) * BM, kk * BKB:(kk + 1) * BKB], A_s[s, :, :],
                     barrier=loaded[s])
          T.tma_copy(W[by * BN:(by + 1) * BN, kk * BKB:(kk + 1) * BKB], W_s[s, :, :],
                     barrier=loaded[s])
          T.tma_copy(AS[kk * 4:(kk + 1) * 4, bx * BM:(bx + 1) * BM], AS_s[s, :, :],
                     barrier=loaded[s])
          T.tma_copy(WS[kk * 4:(kk + 1) * 4, by * BN:(by + 1) * BN], WS_s[s, :, :],
                     barrier=loaded[s])
        else:
          if NL > 0:
            c = kk - KB
            T.tma_copy(LA[bx * BM:(bx + 1) * BM, c * 128:(c + 1) * 128], A_s[s, :, :],
                       barrier=loaded[s])
            T.tma_copy(LU[by * BN:(by + 1) * BN, c * 128:(c + 1) * 128], W_s[s, :, :],
                       barrier=loaded[s])
        T.mbarrier_arrive(loaded[s])
      sched.next_tile()

  @T.macro
  def dequantizer(A_s, W_s, AS_s, WS_s, A_d, W_d, loaded, consumed_dq, deq_full, deq_empty, wid,
                  q):
    sched = scheduler()
    sched.init(wid)
    while sched.valid():
      it = sched.current_iter
      for kk in T.serial(NSTEP):
        phase = it * NSTEP + kk
        s = phase % S
        if kk < KB:
          T.mbarrier_wait_parity(loaded[s], (phase // S) & 1)
          if (_debug & 1) == 0:
            T.call_extern("handle", f"svdq_tl_dq_int4_stage<{bf}, {a_signed}, {BM}, {BN}>", q,
                          T.min(4, NG - kk * 4), it * NG + kk * 4, T.address_of(A_s[s, 0, 0]),
                          T.address_of(W_s[s, 0, 0]), T.address_of(AS_s[s, 0, 0]),
                          T.address_of(WS_s[s, 0, 0]), T.address_of(A_d[0, 0, 0]),
                          T.address_of(W_d[0, 0, 0]), T.address_of(deq_full[0]),
                          T.address_of(deq_empty[0]))
        # The stage's codes have been read (or it was a LoRA stage): one arrival per warp.
        T.call_extern("handle", "svdq_tl_warp_arrive", T.address_of(consumed_dq[s]))
      sched.next_tile()

  @T.macro
  def mma_issuer(A_s, W_s, A_d, W_d, C_tmem, loaded, consumed_mma, deq_full, deq_empty, tmem_full,
                 tmem_empty, wid):
    sched = scheduler()
    sched.init(wid)
    while sched.valid():
      it = sched.current_iter
      buf = it % NBUF
      T.mbarrier_wait_parity(tmem_empty[buf], ((it // NBUF) & 1) ^ 1)
      T.tcgen05_after_thread_sync()
      for kk in T.serial(NSTEP):
        phase = it * NSTEP + kk
        s = phase % S
        if kk < KB:
          for g in T.serial(4):
            if kk * 4 + g < NG:
              gc = it * NG + kk * 4 + g
              d = gc % 2
              T.mbarrier_wait_parity(deq_full[d], (gc // 2) & 1)
              T.tcgen05_after_thread_sync()
              if (_debug & 2) == 0:
                T.call_extern("handle", "svdq_tl_f16_stage", C_tmem.data, buf * BN,
                              T.address_of(A_d[d, 0, 0]), T.address_of(W_d[d, 0, 0]), idesc, 4,
                              T.if_then_else(kk * 4 + g == 0, 0, 1))
              T.tcgen05_mma_arrive(deq_empty[d])
          # Elected commit (count 1), like the LoRA stages below, keeps one arrival per stage use.
          T.tcgen05_mma_arrive(consumed_mma[s])
        else:
          if NL > 0:
            c = kk - KB
            T.mbarrier_wait_parity(loaded[s], (phase // S) & 1)
            T.tcgen05_after_thread_sync()
            T.call_extern("handle", "svdq_tl_f16_stage", C_tmem.data, buf * BN,
                          T.address_of(A_s[s, 0, 0]), T.address_of(W_s[s, 0, 0]), idesc,
                          T.min(4, (rank - c * 64) // 16), 1)
            T.tcgen05_mma_arrive(consumed_mma[s])
      T.tcgen05_mma_arrive(tmem_full[buf])
      sched.next_tile()

  @T.macro
  def epilogue(C, Bias, C_tmem, C_local, C_out, Bv, tmem_full, tmem_empty, wid):
    sched = scheduler()
    sched.init(wid)
    while sched.valid():
      bx, by = sched.m_idx, sched.n_idx
      it = sched.current_iter
      buf = it % NBUF
      row0 = bx * BM
      col_base = by * BN
      if has_bias:
        for c in T.Parallel(BN):
          Bv[c] = T.if_then_else(col_base + c < N, Bias[col_base + c], T.cast(0, dt))
        T.sync_threads(9, 128)
      T.mbarrier_wait_parity(tmem_full[buf], (it // NBUF) & 1)
      T.tcgen05_after_thread_sync()
      for i in T.unroll(BN // SUB):
        T.copy(C_tmem[buf, :, i * SUB:(i + 1) * SUB], C_local)
        for r, c in T.Parallel(BM, SUB):
          v = C_local[r, c]
          if has_bias:
            v = v + T.cast(Bv[i * SUB + c], f32)
          C_out[r, c] = T.cast(v, dt)
        T.copy(C_out, C[row0:row0 + BM, col_base + i * SUB:col_base + (i + 1) * SUB])
      T.tcgen05_before_thread_sync()
      T.mbarrier_arrive(tmem_empty[buf])
      if has_bias:
        T.sync_threads(9, 128)
      sched.next_tile()

  @T.prim_func
  def gemm_w4a4_int4(a_ptr: T.ptr, as_ptr: T.ptr, w_ptr: T.ptr, ws_ptr: T.ptr, la_ptr: T.ptr,
                     lu_ptr: T.ptr, bias_ptr: T.ptr, c_ptr: T.ptr):
    A = T.make_tensor(a_ptr, (M, K // 2), u8)
    AS = T.make_tensor(as_ptr, (NG, M_pad), dt)
    W = T.make_tensor(w_ptr, (N, K // 2), u8)
    WS = T.make_tensor(ws_ptr, (NG, N), dt)
    LA = T.make_tensor(la_ptr, (M, LRB), u8)
    LU = T.make_tensor(lu_ptr, (N, LRB), u8)
    Bias = T.make_tensor(bias_ptr, (N,), dt)
    C = T.make_tensor(c_ptr, (M, N), dt)

    with T.Kernel(workers, threads=THREADS) as block_id:
      T.import_source(MMA_HELPERS + DEQUANT_HELPERS)
      A_s = T.alloc_shared((S, BM, BKB), u8)
      W_s = T.alloc_shared((S, BN, BKB), u8)
      AS_s = T.alloc_shared((S, 4, BM), dt)
      WS_s = T.alloc_shared((S, 4, BN), dt)
      A_d = T.alloc_shared((2, BM, 64), dt)
      W_d = T.alloc_shared((2, BN, 64), dt)
      T.annotate_layout({
        A_s: _sw(A_s, k_major=True),
        W_s: _sw(W_s, k_major=True),
        A_d: _sw(A_d, k_major=True),
        W_d: _sw(W_d, k_major=True),
      })
      C_tmem = T.alloc_tmem([NBUF, BM, BN], f32)
      C_local = T.alloc_fragment((BM, SUB), f32)
      C_out = T.alloc_fragment((BM, SUB), dt)
      Bv = T.alloc_shared((BN,), dt)
      Aw = T.make_tensor_from_addr(T.address_of(A_s[0, 0, 0]), (BM, 16),
                                   T.bfloat16,
                                   storage_scope="shared.dyn")
      Bw = T.make_tensor_from_addr(T.address_of(W_s[0, 0, 0]), (BN, 16),
                                   T.bfloat16,
                                   storage_scope="shared.dyn")
      wbar = T.alloc_barrier([1])
      wflag = T.alloc_shared((1,), i32)
      loaded = T.alloc_barrier([32] * S)
      consumed_dq = T.alloc_barrier([NDQW] * S)
      consumed_mma = T.alloc_barrier([1] * S)
      deq_full = T.alloc_barrier([NDQW] * 2)
      deq_empty = T.alloc_barrier([1] * 2)
      tmem_full = T.alloc_barrier([1] * NBUF)
      tmem_empty = T.alloc_barrier([128] * NBUF)

      tx = T.get_thread_binding()
      wid = block_id
      if tx < 32:
        producer(A, AS, W, WS, LA, LU, A_s, W_s, AS_s, WS_s, loaded, consumed_dq, consumed_mma, wid)
      elif tx < 64:
        # TMEM layout witness (never executed): a native tcgen05 GEMM into C_tmem.
        if wflag[0] == 0x13579BDF:
          T.tcgen05_gemm(Aw, Bw, C_tmem[0, :, :], transpose_B=True, mbar=wbar, clear_accum=True)
        mma_issuer(A_s, W_s, A_d, W_d, C_tmem, loaded, consumed_mma, deq_full, deq_empty,
                   tmem_full, tmem_empty, wid)
      elif tx >= 128 and tx < 128 + NDQ:
        dequantizer(A_s, W_s, AS_s, WS_s, A_d, W_d, loaded, consumed_dq, deq_full, deq_empty,
                    wid, tx - 128)
      elif tx >= 128 + NDQ:
        epilogue(C, Bias, C_tmem, C_local, C_out, Bv, tmem_full, tmem_empty, wid)
      T.sync_threads()

  return gemm_w4a4_int4


@cached_builder
def gemm_w4a4_int4(M: int,
                   N: int,
                   K: int,
                   R: int,
                   rank: int,
                   has_bias: bool,
                   dtype: str = "bfloat16",
                   act_unsigned: bool = False,
                   block_N: int = 128,
                   num_stages: int = 4,
                   group_size: int = 2,
                   column_major: bool = False,
                   workers: int | None = None,
                   dq_threads: int = 256,
                   _debug: int = 0) -> TLKernel:
  """Compiled INT4 SVDQ GEMM: ``k(a, as, w, ws, la, lu, bias, c, stream=s)``."""

  f = make_gemm_w4a4_int4(M,
                          N,
                          K,
                          R,
                          rank=rank,
                          has_bias=has_bias,
                          dtype=dtype,
                          act_unsigned=act_unsigned,
                          block_N=block_N,
                          num_stages=num_stages,
                          group_size=group_size,
                          column_major=column_major,
                          workers=workers,
                          dq_threads=dq_threads,
                          _debug=_debug)
  name = (f"svdq_tl_gemm_int4_{M}x{N}x{K}_r{rank}of{R}_{dtype}_bn{block_N}_s{num_stages}"
          f"_g{group_size}{'_cm' if column_major else '_rm'}{'_b' if has_bias else ''}"
          f"{'_u' if act_unsigned else ''}_dq{dq_threads}{f'_dbg{_debug}' if _debug else ''}")
  return compile_prim(f, name, meta=dict(M=M, N=N, K=K, R=R, dtype=dtype))


__all__ = ["make_gemm_w4a4_int4", "gemm_w4a4_int4"]
