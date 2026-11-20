"""TileLang NVFP4 SVDQuant W4A4 kernels for Blackwell tcgen05 (tuned for Jetson Thor, sm_110a).

GEMM contract (same math as the CuTe kernel, see ``csrc/kernels/svdq/cute/fp4/gemm_w4a4.h``)::

  out[M, N] = BF16( s[n] * (A_q @ W_q^T + D @ L1'^T) + bias[n] )      s = alpha * wcscales
  L1' = L1 / s (folded once at load time, see ``_layouts.fold_lora_up``)

* ``A_q`` / ``W_q``: E2M1 codes ``uint8 [rows, K / 2]`` + UE4M3 scales per 16 K in CUTLASS 128x4 atoms;
* ``D`` = LoRA-down activations ``bf16 [M, R_pad]``, ``L1'`` = folded LoRA-up ``bf16 [N, R_pad]``.

Kernel structure (persistent, warp-specialized, one CTA per SM):

* warp 0: TMA producer. Per tile: ``ceil(K / 256)`` NVFP4 stages (A/W 128 B rows + one 2 KB SF
  box each) followed by ``R_pad / 64`` LoRA stages that reuse the same stage buffers (one 64-rank
  BF16 chunk is one 128 B row);
* warp 1: tcgen05 issuer. NVFP4 stages: 4 + 4 * NB ``tcgen05.cp`` scale copies and 4 x
  ``kind::mxf4nvf4.block16`` MMAs; LoRA stages: up to 4 x ``kind::f16`` MMAs, all into the same
  FP32 TMEM accumulator (double-buffered for BN = 128);
* warps 4..7 (and 8..11 when BN = 256): epilogue. ``tcgen05.ld`` 128 x 64 sub-tiles, ``v * s[n] +
  bias[n]``, BF16, smem staging, TMA store.

Bandwidth notes (Thor: ~260 GB/s DRAM, 32 MB L2, ~100 GB/s L2->SM per SM): the BF16 output is the
largest stream, so it is written exactly once (no split-K, no partial-tile round trips); tiles are
rasterized so concurrently running CTAs share the W tile in L2; LoRA is fused (no extra pass over
the output); no 256-row padding copies are needed because TMA zero-fills tails.
"""

from __future__ import annotations

from ._compile import TLKernel, cached_builder, compile_prim, num_sms
from ._layouts import ceil_div
from ._ptx import MMA_HELPERS, QUANT_HELPERS, f16_instr_desc, nvfp4_instr_desc

_EPI_BAR = 8  # first named barrier id used by the epilogue warpgroups


def make_gemm_w4a4_fp4(M: int,
                       N: int,
                       K: int,
                       R: int,
                       *,
                       rank: int | None = None,
                       has_scale: bool,
                       has_bias: bool,
                       block_N: int = 128,
                       num_stages: int = 4,
                       group_size: int = 1,
                       column_major: bool = True,
                       cluster_m: bool = False,
                       workers: int | None = None,
                       nsf: int = 2,
                       out_evict_first: bool = False,
                       w_evict_last: bool = False,
                       direct_store: bool = False,
                       _debug: int = 0):
  """Build the TileLang PrimFunc of the fused NVFP4 SVDQ GEMM.

  :param M: Rows of the activation (any value; tails are handled by TMA).
  :param N: Output features (multiple of 128).
  :param K: Input features (multiple of 64).
  :param R: Padded LoRA rank (multiple of 64, 0 disables the LoRA stages).
  :param rank: Actual LoRA rank (multiple of 16, <= R); K16 MMAs beyond it are skipped, so the
    padding columns of the LoRA operands are never read by the tensor cores.
  :param has_scale: Whether the fp32 per-channel epilogue scale ``s[n]`` is applied.
  :param has_bias: Whether a BF16 bias is added.
  :param block_N: 128 (double-buffered accumulator) or 256 (single wide accumulator, two
    epilogue warpgroups).
  :param num_stages: Shared-memory pipeline depth.
  :param group_size: Tile-rasterization group size of the persistent scheduler.
  :param column_major: Traverse M tiles fastest (concurrent CTAs share one W tile in L2).
  :param cluster_m: 2-CTA clusters owning adjacent M tiles; the W tile, its scale atoms and the
    LoRA-up chunk are TMA-multicast to both CTAs (halves the dominant L2->SM weight traffic).
  :param workers: Persistent CTAs (default: number of SMs).
  :param nsf: Rotating TMEM scale-factor regions.
  :param out_evict_first: TMA-store the output with the L2 ``evict_first`` policy (it is never
    re-read by this kernel), keeping the reused operands resident.
  :param w_evict_last: TMA-load W / its scales with ``evict_last`` (re-read by every M tile).
  :param direct_store: Store the BF16 output straight from registers (each thread writes 128 B
    row segments) instead of smem staging + TMA store; frees 16 KB of shared memory per epilogue
    warpgroup for a deeper operand pipeline.
  :param _debug: Timing experiments only (results are wrong): bit 0 skips the epilogue math and
    stores, bit 1 skips the TMA loads, bit 2 skips the scale-factor copies,
    bit 3 skips only the output TMA store, bit 4 skips only the epilogue math.
  :returns: ``prim_func(a, asf, w, wsf, la, lu, scale, bias, c)`` taking raw pointers.
  """

  import tilelang.language as T
  from tilelang.layout import make_tcgen05mma_swizzled_layout as _sw

  assert N % 128 == 0, N
  assert K % 64 == 0, K
  assert R % 64 == 0, R
  rank = R if rank is None else rank
  assert rank % 16 == 0 and rank <= R and (R == 0 or rank > R - 64), (rank, R)
  assert block_N in (128, 256), block_N
  BM, BN, BKB, S = 128, block_N, 128, num_stages
  NB = BN // 128
  wide = BN == 256
  NBUF = 1 if wide else 2
  NEPI = 2 if wide else 1
  THREADS = 128 + 128 * NEPI
  SFR = 64 if wide else 32
  SUB = 64
  VEC = BN // NEPI  # columns owned by one epilogue warpgroup per tile
  KB = ceil_div(K, 256)  # NVFP4 stages per tile (a partial last stage is zero-filled by TMA)
  NL = R // 64  # LoRA stages per tile
  NSTEP = KB + NL
  m_blocks = ceil_div(M, BM)
  n_blocks = ceil_div(N, BN)
  KA = K // 64  # 64-K scale atoms per 128-row block
  LRB = 2 * R if R > 0 else 128  # LoRA row bytes (dummy when R == 0)
  csize = 2 if cluster_m else 1
  workers = workers or num_sms()
  assert workers % csize == 0, (workers, csize)
  w_mask = 0b11 if cluster_m else None
  w_evict = "evict_last" if w_evict_last else None
  out_evict = "evict_first" if out_evict_first else None
  idesc = nvfp4_instr_desc(BM, BN)
  idesc_lora = f16_instr_desc(BM, BN, "bfloat16")
  f32, bf16, u8, u32, i32 = T.float32, T.bfloat16, T.uint8, T.uint32, T.int32

  def scheduler():
    return T.PersistentTileScheduler(m_blocks,
                                     n_blocks,
                                     num_workers=workers // csize,
                                     swizzle_size=group_size,
                                     cluster_size=csize,
                                     column_major=column_major)

  def tile_coords(sched, rank_in_cluster):
    if cluster_m:
      return sched.m_idx * 2 + rank_in_cluster, sched.n_idx
    return sched.m_idx, sched.n_idx

  def kernel_ctx():
    if cluster_m:
      return T.ClusterKernel(workers, threads=THREADS, cluster_dims=2)
    return T.Kernel(workers, threads=THREADS)

  @T.macro
  def load_fp4(A, Asf, W, Wsf, A_s, W_s, SFA_s, SFW_s, loaded, s, bx, by, kk):
    T.tma_copy(A[bx * BM:(bx + 1) * BM, kk * BKB:(kk + 1) * BKB], A_s[s, :, :], barrier=loaded[s])
    ra = bx * KA + kk * 4
    T.tma_copy(Asf[ra:ra + 4, 0:128], SFA_s[s, :, :], barrier=loaded[s])
    T.tma_copy(W[by * BN:(by + 1) * BN, kk * BKB:(kk + 1) * BKB],
               W_s[s, :, :],
               barrier=loaded[s],
               cluster_mask=w_mask,
               eviction_policy=w_evict)
    for i in T.unroll(NB):
      rw = (by * NB + i) * KA + kk * 4
      T.tma_copy(Wsf[rw:rw + 4, 0:128],
                 SFW_s[s, i * 4:(i + 1) * 4, :],
                 barrier=loaded[s],
                 cluster_mask=w_mask,
                 eviction_policy=w_evict)

  @T.macro
  def load_lora(LA, LU, A_s, W_s, loaded, s, bx, by, c):
    T.tma_copy(LA[bx * BM:(bx + 1) * BM, c * 128:(c + 1) * 128], A_s[s, :, :], barrier=loaded[s])
    T.tma_copy(LU[by * BN:(by + 1) * BN, c * 128:(c + 1) * 128],
               W_s[s, :, :],
               barrier=loaded[s],
               cluster_mask=w_mask)

  @T.macro
  def producer(A, Asf, W, Wsf, LA, LU, A_s, W_s, SFA_s, SFW_s, loaded, consumed, wid, crank):
    sched = scheduler()
    sched.init(wid)
    while sched.valid():
      bx, by = tile_coords(sched, crank)
      for kk in T.serial(NSTEP):
        phase = sched.current_iter * NSTEP + kk
        s = phase % S
        T.mbarrier_wait_parity(consumed[s], ((phase // S) & 1) ^ 1)
        if _debug & 2:
          pass
        elif NL > 0:
          if kk < KB:
            load_fp4(A, Asf, W, Wsf, A_s, W_s, SFA_s, SFW_s, loaded, s, bx, by, kk)
          else:
            load_lora(LA, LU, A_s, W_s, loaded, s, bx, by, kk - KB)
        else:
          load_fp4(A, Asf, W, Wsf, A_s, W_s, SFA_s, SFW_s, loaded, s, bx, by, kk)
        T.mbarrier_arrive(loaded[s])
      sched.next_tile()
    if cluster_m:
      # Drain: both CTAs' final MMA commits arrive (multicast) on this CTA's `consumed`; the CTA
      # must not exit while its partner may still multicast into its shared memory.
      total = sched.current_iter * NSTEP
      for j in T.serial(S):
        p = total + j
        T.mbarrier_wait_parity(consumed[p % S], ((p // S) & 1) ^ 1)

  @T.macro
  def issue_fp4(A_s, W_s, SFA_s, SFW_s, C_tmem, SF_tmem, s, buf, phase, kk):
    T.call_extern("handle", f"svdq_tl_nvfp4_stage<{NB}, 4, {'false' if _debug & 4 else 'true'}>",
                  C_tmem.data, buf * BN,
                  T.address_of(A_s[s, 0, 0]), T.address_of(W_s[s, 0, 0]), idesc, SF_tmem.data,
                  (phase % nsf) * SFR, T.address_of(SFA_s[s, 0, 0]), T.address_of(SFW_s[s, 0, 0]),
                  T.if_then_else(kk == 0, 0, 1))

  @T.macro
  def release_stage(consumed, s):
    if cluster_m:
      T.call_extern("handle", "svdq_tl_commit_mc", T.address_of(consumed[s]), 0b11)
    else:
      T.tcgen05_mma_arrive(consumed[s])

  @T.macro
  def mma_issuer(A_s, W_s, SFA_s, SFW_s, C_tmem, SF_tmem, loaded, consumed, tmem_full, tmem_empty,
                 wid, Aw, Bw, wbar, wflag):
    # Never executed (the flag is never written): a TileLang-native tcgen05 GEMM into C_tmem pins
    # the TMEM accumulator layout used by the epilogue's T.copy(C_tmem -> fragment).
    if wflag[0] == 0x13579BDF:
      T.tcgen05_gemm(Aw, Bw, C_tmem[0, :, :], transpose_B=True, mbar=wbar, clear_accum=True)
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
        T.mbarrier_wait_parity(loaded[s], (phase // S) & 1)
        T.tcgen05_after_thread_sync()
        if NL > 0:
          if kk < KB:
            issue_fp4(A_s, W_s, SFA_s, SFW_s, C_tmem, SF_tmem, s, buf, phase, kk)
          else:
            c = kk - KB
            T.call_extern("handle", "svdq_tl_f16_stage", C_tmem.data, buf * BN,
                          T.address_of(A_s[s, 0, 0]), T.address_of(W_s[s, 0, 0]), idesc_lora,
                          T.min(4, (rank - c * 64) // 16), 1)
        else:
          issue_fp4(A_s, W_s, SFA_s, SFW_s, C_tmem, SF_tmem, s, buf, phase, kk)
        release_stage(consumed, s)
      T.tcgen05_mma_arrive(tmem_full[buf])
      sched.next_tile()

  @T.macro
  def store_sub(C, Sv, Bv, C_local, C_out, C_shared, row0, col0, coff, bar):
    """One 128 x 64 sub-tile: fp32 ``acc * s[n] + bias[n]`` -> BF16 -> smem -> TMA store.
    ``Sv`` / ``Bv`` hold this warpgroup's per-tile column vectors (staged in shared memory once
    per tile, so the 128 threads do not each re-read them from global memory); ``coff`` is the
    sub-tile's column offset inside them."""
    if (_debug & 1) == 0:
      if (_debug & 16) == 0:
        for r, c in T.Parallel(BM, SUB):
          v = C_local[r, c]
          if has_scale:
            v = v * Sv[coff + c]
          if has_bias:
            v = v + T.cast(Bv[coff + c], f32)
          C_out[r, c] = T.cast(v, bf16)
      if direct_store:
        T.copy(C_out, C[row0:row0 + BM, col0:col0 + SUB])
      else:
        T.copy(C_out, C_shared)
        if (_debug & 8) == 0:
          T.copy(C_shared, C[row0, col0], eviction_policy=out_evict)
        # TileLang orders the staging writes against the previous TMA store only inside one loop
        # iteration; one named barrier per store keeps the next sub-tile from overwriting
        # C_shared while the elected thread's TMA store may still be reading it.
        T.sync_threads(bar, 128)

  @T.macro
  def stage_vectors(Sc, Bias, Sv, Bv, col_base, bar):
    if has_scale or has_bias:
      for c in T.Parallel(VEC):
        if has_scale:
          Sv[c] = T.if_then_else(col_base + c < N, Sc[col_base + c], T.cast(0, f32))
        if has_bias:
          Bv[c] = T.if_then_else(col_base + c < N, Bias[col_base + c], T.cast(0, bf16))
      T.sync_threads(bar, 128)

  @T.macro
  def epilogue_role(C, Sc, Bias, C_tmem, F, tmem_full, tmem_empty, wid, crank, g):
    C_local, U_local, C_out, C_shared, Sv, Bv = F
    bar = _EPI_BAR + g
    sched = scheduler()
    sched.init(wid)
    while sched.valid():
      bx, by = tile_coords(sched, crank)
      it = sched.current_iter
      buf = it % NBUF
      row0 = bx * BM
      live = row0 < M  # the partner of an odd M-tile count owns an out-of-range tile
      col_base = by * BN + g * VEC
      # The previous tile's last store_sub ended with a barrier, so Sv/Bv are free to refill;
      # these loads overlap the wait for the accumulator.
      stage_vectors(Sc, Bias, Sv, Bv, col_base, bar)
      T.mbarrier_wait_parity(tmem_full[buf], (it // NBUF) & 1)
      T.tcgen05_after_thread_sync()
      if wide:
        # Copy this warpgroup's 128 columns out of TMEM first, then release the accumulator so the
        # next tile's MMAs overlap this tile's epilogue math and stores.
        T.copy(C_tmem[buf, :, g * 2 * SUB:(g * 2 + 1) * SUB], C_local)
        T.copy(C_tmem[buf, :, (g * 2 + 1) * SUB:(g * 2 + 2) * SUB], U_local)
        T.tcgen05_before_thread_sync()
        T.mbarrier_arrive(tmem_empty[buf])
        if live:
          if col_base < N:
            store_sub(C, Sv, Bv, C_local, C_out, C_shared, row0, col_base, 0, bar)
          if col_base + SUB < N:
            store_sub(C, Sv, Bv, U_local, C_out, C_shared, row0, col_base + SUB, SUB, bar)
      else:
        if live:
          for i in T.unroll(BN // SUB):
            T.copy(C_tmem[buf, :, i * SUB:(i + 1) * SUB], C_local)
            store_sub(C, Sv, Bv, C_local, C_out, C_shared, row0, col_base + i * SUB, i * SUB, bar)
        T.tcgen05_before_thread_sync()
        T.mbarrier_arrive(tmem_empty[buf])
      sched.next_tile()

  def epi_frags():
    C_local = T.alloc_fragment((BM, SUB), f32)
    U_local = T.alloc_fragment((BM, SUB), f32)
    C_out = T.alloc_fragment((BM, SUB), bf16)
    C_shared = None if direct_store else T.alloc_shared((BM, SUB), bf16)
    Sv = T.alloc_shared((VEC,), f32)
    Bv = T.alloc_shared((VEC,), bf16)
    return C_local, U_local, C_out, C_shared, Sv, Bv

  @T.prim_func
  def gemm_w4a4_fp4(a_ptr: T.ptr, asf_ptr: T.ptr, w_ptr: T.ptr, wsf_ptr: T.ptr, la_ptr: T.ptr,
                    lu_ptr: T.ptr, scale_ptr: T.ptr, bias_ptr: T.ptr, c_ptr: T.ptr):
    A = T.make_tensor(a_ptr, (M, K // 2), u8)
    Asf = T.make_tensor(asf_ptr, (m_blocks * KA, 128), u32)
    W = T.make_tensor(w_ptr, (N, K // 2), u8)
    Wsf = T.make_tensor(wsf_ptr, ((N // 128) * KA, 128), u32)
    LA = T.make_tensor(la_ptr, (M, LRB), u8)
    LU = T.make_tensor(lu_ptr, (N, LRB), u8)
    Sc = T.make_tensor(scale_ptr, (N,), f32)
    Bias = T.make_tensor(bias_ptr, (N,), bf16)
    C = T.make_tensor(c_ptr, (M, N), bf16)

    with kernel_ctx() as block_id:
      T.import_source(MMA_HELPERS)
      A_s = T.alloc_shared((S, BM, BKB), u8)
      W_s = T.alloc_shared((S, BN, BKB), u8)
      SFA_s = T.alloc_shared((S, 4, 128), u32)
      SFW_s = T.alloc_shared((S, 4 * NB, 128), u32)
      T.annotate_layout({A_s: _sw(A_s, k_major=True), W_s: _sw(W_s, k_major=True)})
      C_tmem = T.alloc_tmem([NBUF, BM, BN], f32)
      SF_tmem = T.alloc_tmem([BM, SFR * nsf], u32)
      Aw = T.make_tensor_from_addr(T.address_of(A_s[0, 0, 0]), (BM, 16),
                                   bf16,
                                   storage_scope="shared.dyn")
      Bw = T.make_tensor_from_addr(T.address_of(W_s[0, 0, 0]), (BN, 16),
                                   bf16,
                                   storage_scope="shared.dyn")
      wbar = T.alloc_barrier([1])
      wflag = T.alloc_shared((1,), i32)
      F0 = epi_frags()
      F1 = epi_frags() if wide else None
      loaded = T.alloc_barrier([32] * S)
      if cluster_m:
        consumed = T.alloc_cluster_barrier([2] * S)
      else:
        consumed = T.alloc_barrier([1] * S)
      tmem_full = T.alloc_barrier([1] * NBUF)
      tmem_empty = T.alloc_barrier([128 * NEPI] * NBUF)

      tx = T.get_thread_binding()
      crank = T.block_rank_in_cluster() if cluster_m else 0
      if cluster_m:
        T.assume(crank < 2)
      wid = block_id // csize
      if tx < 32:
        producer(A, Asf, W, Wsf, LA, LU, A_s, W_s, SFA_s, SFW_s, loaded, consumed, wid, crank)
      elif tx < 64:
        mma_issuer(A_s, W_s, SFA_s, SFW_s, C_tmem, SF_tmem, loaded, consumed, tmem_full,
                   tmem_empty, wid, Aw, Bw, wbar, wflag)
      elif tx >= 128 and tx < 256:
        epilogue_role(C, Sc, Bias, C_tmem, F0, tmem_full, tmem_empty, wid, crank, 0)
      elif wide and tx >= 256:
        epilogue_role(C, Sc, Bias, C_tmem, F1, tmem_full, tmem_empty, wid, crank, 1)
      T.sync_threads()
      if cluster_m:
        T.cluster_sync()

  return gemm_w4a4_fp4


@cached_builder
def gemm_w4a4_fp4(M: int,
                  N: int,
                  K: int,
                  R: int,
                  rank: int,
                  has_scale: bool,
                  has_bias: bool,
                  block_N: int = 128,
                  num_stages: int = 4,
                  group_size: int = 1,
                  column_major: bool = True,
                  cluster_m: bool = False,
                  workers: int | None = None,
                  out_evict_first: bool = False,
                  w_evict_last: bool = False,
                  direct_store: bool = False,
                  _debug: int = 0) -> TLKernel:
  """Compiled fused NVFP4 SVDQ GEMM: ``k(a, asf, w, wsf, la, lu, scale, bias, c, stream=s)``."""

  f = make_gemm_w4a4_fp4(M,
                         N,
                         K,
                         R,
                         rank=rank,
                         has_scale=has_scale,
                         has_bias=has_bias,
                         block_N=block_N,
                         num_stages=num_stages,
                         group_size=group_size,
                         column_major=column_major,
                         cluster_m=cluster_m,
                         workers=workers,
                         out_evict_first=out_evict_first,
                         w_evict_last=w_evict_last,
                         direct_store=direct_store,
                         _debug=_debug)
  name = (f"svdq_tl_gemm_fp4_{M}x{N}x{K}_r{rank}of{R}_bn{block_N}_s{num_stages}_g{group_size}"
          f"{'_cm' if column_major else '_rm'}{'_mc' if cluster_m else ''}"
          f"{'_sc' if has_scale else ''}{'_oef' if out_evict_first else ''}"
          f"{'_wel' if w_evict_last else ''}{'_ds' if direct_store else ''}"
          f"{f'_dbg{_debug}' if _debug else ''}"
          f"{'_b' if has_bias else ''}")
  return compile_prim(f, name, meta=dict(M=M, N=N, K=K, R=R, block_N=block_N, stages=num_stages))


__all__ = ["make_gemm_w4a4_fp4", "gemm_w4a4_fp4", "QUANT_HELPERS"]
