"""TileLang NVFP4 SVDQuant W4A4 GEMM for Blackwell tcgen05 (tuned for Jetson Thor, sm_110a).

GEMM contract (same math as the CuTe kernel, ``csrc/kernels/svdq/cute/fp4/gemm/gemm_w4a4.cuh``)::

  out[M, N] = BF16( s[n] * (A_q @ W_q^T + D @ L1'^T) + bias[n] )      s = alpha * wcscales
  L1' = L1 / s (folded once at load time, see ``_layouts.fold_lora_up``)

* ``A_q`` / ``W_q``: E2M1 codes ``uint8 [rows, K / 2]`` + UE4M3 scales per 16 K in CUTLASS 128x4
  atoms; ``D`` = LoRA-down activations ``bf16 [M, R_pad]``, ``L1'`` = folded LoRA-up
  ``bf16 [N, R_pad]``.

Kernel structure (persistent, warp-specialized, one CTA per SM, 2-CTA clusters by default):

* warp 0 -- TMA producer. Per tile ``ceil(K / 256)`` NVFP4 stages (A / W 128 B rows + their 2 KB
  scale-atom boxes) followed by ``R_pad / 64`` LoRA stages that reuse the stage buffers;
* warp 1 -- tcgen05 issuer: per NVFP4 stage the scale-atom copies (``tcgen05.cp``) and 4
  ``kind::mxf4nvf4.block16`` MMAs, per LoRA stage up to 4 ``kind::f16`` MMAs, all into one FP32
  TMEM accumulator slot;
* 1 (BN = 128) or 2 (BN = 256) epilogue warpgroups: ``tcgen05.ld`` 64-column sub-tiles,
  ``acc * s[n] + bias[n]``, BF16, 256-bit stores straight from registers with an L2
  ``evict_first`` hint (the output is the largest stream and is never re-read).

Operand sharing in a cluster (the mainloop is bound by the bytes each SM receives from L2):

* ``cta2`` (default): ``tcgen05.mma.cta_group::2``, a 256 x 256 tile per CTA pair. Each CTA loads
  its own 128 A rows and *half* of the 256 W rows; the pair's tensor cores read the other half
  from the peer's shared memory. Per 128 x 256 output block an SM receives 128 + 128 operand
  rows per K step;
* ``cluster`` (cta_group::1): W stage TMA-multicast to ``cluster`` CTAs owning adjacent M tiles.
  Every SM still receives the full 256 W rows (128 + 256 rows per K step).

TMEM (512 columns): BN = 256 uses two *overlapping* accumulator slots ``[0, 256)`` and
``[192, 448)`` plus the scale-factor region ``[448, 512)``. The epilogue drains the 64 shared
columns of a slot first and then releases the MMA warp, so the next tile's MMAs run while the
remaining 192 columns are converted and stored (CUTLASS's overlapping-accumulator schedule).
BN = 128 double-buffers ``[0, 128)`` / ``[128, 256)``.

The overlap release (``ovl_free``) is double-buffered by tile parity. Every epilogue thread arrives
once per tile, but a warpgroup (or, for cta2, the peer CTA) that runs ahead can already arrive for
tile ``it + 1`` while another one still owes its arrival for tile ``it``; on a single mbarrier that
early arrival completes tile ``it``'s phase, the MMA warp overwrites TMEM columns that are still
being drained, and whole 64-column sub-tiles of the output come out wrong at random (seen at
M = 19700 with cta2). With one barrier per tile parity, an arrival for ``it + 2`` (the next user
of the same barrier) needs the MMA of ``it + 1``, which waits for tile ``it``'s phase to complete.
"""

from __future__ import annotations

from ._compile import TLKernel, cached_builder, compile_prim, num_sms
from ._layouts import ceil_div
from ._ptx import MMA_HELPERS, f16_instr_desc, nvfp4_instr_desc

_EPI_BAR = 8  # named barrier ids of the epilogue warpgroups (8, 9)
_STORE_POLICY = {None: 0, "evict_first": 1, "no_allocate": 2}
_WITNESS = 0x13579BDF  # never written: guards a TileLang-native 2-CTA MMA (see below)


def make_gemm_w4a4_fp4(M: int,
                       N: int,
                       K: int,
                       R: int,
                       *,
                       rank: int | None = None,
                       has_scale: bool,
                       has_bias: bool,
                       block_N: int = 256,
                       num_stages: int = 5,
                       raster: str = "n",
                       swizzle: int = 2,
                       cta2: bool = True,
                       cluster: int = 2,
                       a_policy: str | None = None,
                       w_policy: str | None = "evict_last",
                       out_policy: str | None = "evict_first",
                       workers: int | None = None,
                       tiled: bool | None = None,
                       _debug: int = 0):
  """Build the TileLang PrimFunc of the fused NVFP4 SVDQ GEMM.

  :param M: Rows of the activation (any value; tails are handled by TMA).
  :param N: Output features (multiple of 128).
  :param K: Input features (multiple of 64).
  :param R: Padded LoRA rank (multiple of 64, 0 disables the LoRA stages).
  :param rank: Actual LoRA rank (multiple of 16, <= R); K16 MMAs beyond it are skipped.
  :param has_scale: Whether the fp32 per-channel epilogue scale ``s[n]`` is applied.
  :param has_bias: Whether a BF16 bias is added.
  :param block_N: 256 (two epilogue warpgroups, overlapping TMEM slots) or 128 (cta_group::1).
  :param num_stages: Shared-memory pipeline depth (a 2-CTA stage is 38 KB, a 1-CTA one 54 KB).
  :param raster: ``"n"`` (N tiles fastest inside an M panel; W is re-streamed per panel) or
    ``"m"`` (M fastest inside an N panel; A is re-streamed per panel). Pick the order whose
    re-streamed operand stays L2 resident.
  :param swizzle: Panel width (tiles along the slow axis) of the persistent tile order.
  :param cta2: Use ``tcgen05.mma.cta_group::2`` (requires ``block_N == 256``).
  :param cluster: cta_group::1 only: CTAs per cluster (1, 2 or 4) sharing the W stage via TMA
    multicast. Thor fits 10 two-CTA clusters (all 20 SMs) but only 4 four-CTA clusters (16 SMs).
  :param a_policy: L2 eviction policy of the A-side loads (``None`` / ``"evict_first"`` /
    ``"evict_last"``).
  :param w_policy: L2 eviction policy of the W-side loads.
  :param out_policy: L2 policy of the output stores (``None``, ``"evict_first"``,
    ``"no_allocate"``).
  :param workers: Persistent CTAs (default: number of SMs; must be the co-resident CTA count,
    e.g. 16 for 4-CTA clusters on Thor).
  :param tiled: A and W codes in the tiled layout of ``_layouts.tile_codes`` (every 128-row x
    256-K stage box is one contiguous 16 KB chunk); default: ``K % 256 == 0``.
  :param _debug: Timing experiments only (results are wrong): bit 0 skips the output stores,
    bit 1 skips the TMA loads, bit 2 skips the scale-factor copies.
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
  assert raster in ("m", "n"), raster
  assert not (cta2 and block_N != 256), "cta_group::2 needs block_N == 256"
  BM, BN, BKB, S = 128, block_N, 128, num_stages
  NB = BN // 128
  overlap = BN == 256
  NEPI = NB  # epilogue warpgroups, 128 output columns each
  THREADS = 128 + 128 * NEPI
  SUB = 64
  SLOT_STRIDE = 192 if overlap else 128  # TMEM column of accumulator slot s = s * SLOT_STRIDE
  SF0 = 448 if overlap else 256  # TMEM column of the scale-factor region
  KB = ceil_div(K, 256)  # NVFP4 stages per tile (a partial last stage is zero-filled by TMA)
  NL = R // 64  # LoRA stages per tile
  NSTEP = KB + NL
  m_blocks = ceil_div(M, BM)
  n_blocks = ceil_div(N, BN)
  KA = K // 64  # 64-K scale atoms per 128-row block
  LRB = 2 * R if R > 0 else 128  # LoRA row bytes (dummy when R == 0)
  if cta2:
    cluster = 2
  assert cluster in (1, 2, 4), cluster
  csize = cluster
  clustered = csize > 1
  workers = workers or num_sms()
  assert workers % csize == 0, (workers, csize)
  cmask = (1 << csize) - 1
  w_mask = cmask if (clustered and not cta2) else None
  WROWS = BN // 2 if cta2 else BN  # W rows held by one CTA per stage
  tiled = (K % 256 == 0) if tiled is None else tiled
  assert not tiled or K % 256 == 0, K
  m_pad_blocks = m_blocks if tiled else 0
  if cta2:
    idesc = nvfp4_instr_desc(2 * BM, BN)
    idesc_lora = f16_instr_desc(2 * BM, BN, "bfloat16")
    stage_fn = "svdq_tl_nvfp4_stage_2cta<4>"
    lora_fn = "svdq_tl_f16_stage_2cta"
  else:
    idesc = nvfp4_instr_desc(BM, BN)
    idesc_lora = f16_instr_desc(BM, BN, "bfloat16")
    stage_fn = f"svdq_tl_nvfp4_stage<{NB}, 4, {'false' if _debug & 4 else 'true'}>"
    lora_fn = "svdq_tl_f16_stage"
  pol = _STORE_POLICY[out_policy]
  epi_fn = (f"svdq_tl_epi64<{'true' if has_scale else 'false'}, "
            f"{'true' if has_bias else 'false'}, {pol}>")
  has_vec = has_scale or has_bias
  f32, bf16, u8, u32, i32 = T.float32, T.bfloat16, T.uint8, T.uint32, T.int32

  def scheduler():
    return T.PersistentTileScheduler(m_blocks,
                                     n_blocks,
                                     num_workers=workers // csize,
                                     swizzle_size=swizzle,
                                     cluster_size=csize,
                                     column_major=raster == "m")

  def tile_coords(sched, crank):
    if clustered:
      return sched.m_idx * csize + crank, sched.n_idx
    return sched.m_idx, sched.n_idx

  def kernel_ctx():
    if clustered:
      return T.ClusterKernel(workers, threads=THREADS, cluster_dims=csize)
    return T.Kernel(workers, threads=THREADS)

  @T.macro
  def arrive_loaded(loaded, s):
    if cta2:
      T.mbarrier_arrive(loaded[s], 0)  # both producers arrive on the leader's barrier
    else:
      T.mbarrier_arrive(loaded[s])

  @T.macro
  def load_fp4(A, Asf, W, Wsf, A_s, W_s, SFA_s, SFW_s, loaded, s, bx, by, kk, crank):
    # 2-CTA: every load lands in this CTA's shared memory and completes on the leader's
    # barrier (TileLang lowers TMA on a cluster barrier to cp.async.bulk.tensor.cta_group::2).
    if tiled:
      ta = (bx * KB + kk) * BM
      T.tma_copy(A[ta:ta + BM, 0:BKB], A_s[s, :, :], barrier=loaded[s], eviction_policy=a_policy)
    else:
      T.tma_copy(A[bx * BM:(bx + 1) * BM, kk * BKB:(kk + 1) * BKB],
                 A_s[s, :, :],
                 barrier=loaded[s],
                 eviction_policy=a_policy)
    ra = bx * KA + kk * 4
    T.tma_copy(Asf[ra:ra + 4, 0:128], SFA_s[s, :, :], barrier=loaded[s], eviction_policy=a_policy)
    w0 = by * BN + crank * WROWS if cta2 else by * BN
    if tiled:
      for i in T.unroll(WROWS // 128):
        tw = ((w0 // 128 + i) * KB + kk) * 128
        T.tma_copy(W[tw:tw + 128, 0:BKB],
                   W_s[s, i * 128:(i + 1) * 128, :],
                   barrier=loaded[s],
                   cluster_mask=w_mask,
                   eviction_policy=w_policy)
    else:
      T.tma_copy(W[w0:w0 + WROWS, kk * BKB:(kk + 1) * BKB],
                 W_s[s, :, :],
                 barrier=loaded[s],
                 cluster_mask=w_mask,
                 eviction_policy=w_policy)
    for i in T.unroll(NB):
      rw = (by * NB + i) * KA + kk * 4
      T.tma_copy(Wsf[rw:rw + 4, 0:128],
                 SFW_s[s, i * 4:(i + 1) * 4, :],
                 barrier=loaded[s],
                 cluster_mask=w_mask,
                 eviction_policy=w_policy)

  @T.macro
  def load_lora(LA, LU, A_s, W_s, loaded, s, bx, by, c, crank):
    T.tma_copy(LA[bx * BM:(bx + 1) * BM, c * 128:(c + 1) * 128], A_s[s, :, :], barrier=loaded[s])
    w0 = by * BN + crank * WROWS if cta2 else by * BN
    T.tma_copy(LU[w0:w0 + WROWS, c * 128:(c + 1) * 128],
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
            load_fp4(A, Asf, W, Wsf, A_s, W_s, SFA_s, SFW_s, loaded, s, bx, by, kk, crank)
          else:
            load_lora(LA, LU, A_s, W_s, loaded, s, bx, by, kk - KB, crank)
        else:
          load_fp4(A, Asf, W, Wsf, A_s, W_s, SFA_s, SFW_s, loaded, s, bx, by, kk, crank)
        arrive_loaded(loaded, s)
      sched.next_tile()
    if clustered:
      # Drain: the final MMA commits of the cluster arrive (multicast) on this CTA's `consumed`;
      # the CTA must not exit while a partner may still read or multicast into its shared memory.
      total = sched.current_iter * NSTEP
      for j in T.serial(S):
        p = total + j
        T.mbarrier_wait_parity(consumed[p % S], ((p // S) & 1) ^ 1)

  @T.macro
  def release_stage(consumed, s):
    if cta2:
      T.tcgen05_mma_arrive(consumed[s], arrive_2cta=True)
    elif clustered:
      T.call_extern("handle", "svdq_tl_commit_mc", T.address_of(consumed[s]), cmask)
    else:
      T.tcgen05_mma_arrive(consumed[s])

  @T.macro
  def mma_issuer(A_s, W_s, SFA_s, SFW_s, C_tmem, loaded, consumed, tmem_full, ovl_free, acc_free,
                 wid):
    sched = scheduler()
    sched.init(wid)
    while sched.valid():
      it = sched.current_iter
      slot = it % 2
      if overlap:
        # Tile `it` may overwrite the 64 columns it shares with tile it - 1 once every epilogue
        # warpgroup (of both CTAs for cta2) drained its first sub-tile of it - 1, which implies
        # tile it - 2 -- the previous owner of this slot -- is fully drained. The release of tile
        # it - 1 is counted on barrier (it - 1) % 2 (see the module docstring).
        if it > 0:
          T.mbarrier_wait_parity(ovl_free[(it - 1) % 2], ((it - 1) // 2) & 1)
      else:
        T.mbarrier_wait_parity(acc_free[slot], ((it // 2) & 1) ^ 1)
      T.tcgen05_after_thread_sync()
      for kk in T.serial(NSTEP):
        phase = it * NSTEP + kk
        s = phase % S
        T.mbarrier_wait_parity(loaded[s], (phase // S) & 1)
        T.tcgen05_after_thread_sync()
        if kk < KB:
          T.call_extern("handle", stage_fn, C_tmem.data, slot * SLOT_STRIDE,
                        T.address_of(A_s[s, 0, 0]), T.address_of(W_s[s, 0, 0]), idesc, SF0,
                        T.address_of(SFA_s[s, 0, 0]), T.address_of(SFW_s[s, 0, 0]),
                        T.if_then_else(kk == 0, 0, 1))
        else:
          c = kk - KB
          T.call_extern("handle", lora_fn, C_tmem.data, slot * SLOT_STRIDE,
                        T.address_of(A_s[s, 0, 0]), T.address_of(W_s[s, 0, 0]), idesc_lora,
                        T.min(4, (rank - c * 64) // 16), 1)
        release_stage(consumed, s)
      if cta2:
        T.tcgen05_mma_arrive(tmem_full[slot], arrive_2cta=True)
      else:
        T.tcgen05_mma_arrive(tmem_full[slot])
      sched.next_tile()

  @T.macro
  def arrive_ovl(ovl_free, b):
    if cta2:
      T.mbarrier_arrive(ovl_free[b], 0)  # the leader's MMA warp waits for both CTAs
    else:
      T.mbarrier_arrive(ovl_free[b])

  @T.macro
  def epilogue_role(C, Sc, Bias, C_tmem, Sv, Bv, tmem_full, ovl_free, acc_free, wid, crank, g):
    t = T.get_thread_binding() - 128 * (g + 1)  # accumulator row owned by this thread
    bar = _EPI_BAR + g
    sched = scheduler()
    sched.init(wid)
    while sched.valid():
      bx, by = tile_coords(sched, crank)
      it = sched.current_iter
      slot = it % 2
      vb = it % 2
      row = bx * BM + t
      col_base = by * BN + g * 128
      if has_vec:
        # Tile vectors are double-buffered: buffer vb was last read for tile it - 2, and every
        # thread passed this warpgroup's barrier of tile it - 1 after finishing it.
        if has_scale:
          Sv[g, vb, t] = T.if_then_else(col_base + t < N, Sc[col_base + t], T.cast(0, f32))
        if has_bias:
          Bv[g, vb, t] = T.if_then_else(col_base + t < N, Bias[col_base + t], T.cast(0, bf16))
        T.sync_threads(bar, 128)
      # Overlapping slots share TMEM columns [192, 256): slot 0's tile columns 192..255 (the
      # second sub-tile of warpgroup 1) and slot 1's tile columns 0..63 (the first sub-tile of
      # warpgroup 0). The owning warpgroup drains them first, then releases the MMA warp; the
      # other warpgroup releases right away (it finished the previous tile).
      owner = (slot == 0) if g == 1 else (slot == 1)
      if overlap:
        if not owner:
          arrive_ovl(ovl_free, slot)
      T.mbarrier_wait_parity(tmem_full[slot], (it // 2) & 1)
      T.tcgen05_after_thread_sync()
      first = T.if_then_else(slot == 0, g, 0) if overlap else 0
      for jj in T.unroll(2):
        j = (first + jj) % 2
        c0 = col_base + j * SUB
        if _debug & 1:
          live = 0
        else:
          live = T.if_then_else(row < M, T.if_then_else(c0 < N, 1, 0), 0)
        T.call_extern("handle", epi_fn, C_tmem.data, slot * SLOT_STRIDE + g * 128 + j * SUB,
                      T.address_of(Sv[g, vb, j * SUB]), T.address_of(Bv[g, vb, j * SUB]),
                      T.address_of(C[T.min(row, M - 1), T.min(c0, N - SUB)]), live)
        if overlap:
          if jj == 0:
            if owner:
              T.tcgen05_before_thread_sync()
              arrive_ovl(ovl_free, slot)
      if not overlap:
        T.tcgen05_before_thread_sync()
        T.mbarrier_arrive(acc_free[slot])
      sched.next_tile()

  @T.prim_func
  def gemm_w4a4_fp4(a_ptr: T.ptr, asf_ptr: T.ptr, w_ptr: T.ptr, wsf_ptr: T.ptr, la_ptr: T.ptr,
                    lu_ptr: T.ptr, scale_ptr: T.ptr, bias_ptr: T.ptr, c_ptr: T.ptr):
    if tiled:
      A = T.make_tensor(a_ptr, (m_pad_blocks * KB * BM, BKB), u8)
      W = T.make_tensor(w_ptr, ((N // 128) * KB * 128, BKB), u8)
    else:
      A = T.make_tensor(a_ptr, (M, K // 2), u8)
      W = T.make_tensor(w_ptr, (N, K // 2), u8)
    Asf = T.make_tensor(asf_ptr, (m_blocks * KA, 128), u32)
    Wsf = T.make_tensor(wsf_ptr, ((N // 128) * KA, 128), u32)
    LA = T.make_tensor(la_ptr, (M, LRB), u8)
    LU = T.make_tensor(lu_ptr, (N, LRB), u8)
    Sc = T.make_tensor(scale_ptr, (N, ), f32)
    Bias = T.make_tensor(bias_ptr, (N, ), bf16)
    C = T.make_tensor(c_ptr, (M, N), bf16)

    with kernel_ctx() as block_id:
      T.import_source(MMA_HELPERS)
      A_s = T.alloc_shared((S, BM, BKB), u8)
      W_s = T.alloc_shared((S, WROWS, BKB), u8)
      SFA_s = T.alloc_shared((S, 4, 128), u32)
      SFW_s = T.alloc_shared((S, 4 * NB, 128), u32)
      T.annotate_layout({A_s: _sw(A_s, k_major=True), W_s: _sw(W_s, k_major=True)})
      C_tmem = T.alloc_tmem([BM, 512], f32)
      Sv = T.alloc_shared((NEPI, 2, 128), f32)
      Bv = T.alloc_shared((NEPI, 2, 128), bf16)
      if cta2:
        loaded = T.alloc_cluster_barrier([64] * S)  # 2 producer warps (+ the pair's TMA bytes)
        consumed = T.alloc_cluster_barrier([1] * S)
        tmem_full = T.alloc_cluster_barrier([1, 1])
        ovl_free = T.alloc_cluster_barrier([2 * 128 * NEPI] * 2)  # one per tile parity
        acc_free = T.alloc_cluster_barrier([2 * 128 * NEPI] * 2)
        wflag = T.alloc_shared((1, ), i32)
        wbar = T.alloc_barrier([1])
        Aw = T.make_tensor_from_addr(T.address_of(A_s[0, 0, 0]), (BM, 16),
                                     bf16,
                                     storage_scope="shared.dyn")
        Bw = T.make_tensor_from_addr(T.address_of(W_s[0, 0, 0]), (WROWS, 16),
                                     bf16,
                                     storage_scope="shared.dyn")
      else:
        loaded = T.alloc_barrier([32] * S)
        if clustered:
          consumed = T.alloc_cluster_barrier([csize] * S)
        else:
          consumed = T.alloc_barrier([1] * S)
        tmem_full = T.alloc_barrier([1, 1])
        ovl_free = T.alloc_barrier([128 * NEPI] * 2)  # one per tile parity
        acc_free = T.alloc_barrier([128 * NEPI] * 2)

      tx = T.get_thread_binding()
      crank = T.block_rank_in_cluster() if clustered else 0
      if clustered:
        T.assume(crank < csize)
      wid = block_id // csize
      if tx < 32:
        producer(A, Asf, W, Wsf, LA, LU, A_s, W_s, SFA_s, SFW_s, loaded, consumed, wid, crank)
      elif tx < 64:
        if cta2:
          if crank == 0:
            # Never executed (wflag is never written): a TileLang-native cta_group::2 MMA
            # makes the kernel allocate its TMEM with tcgen05.alloc.cta_group::2.
            if wflag[0] == _WITNESS:
              T.tcgen05_gemm(Aw,
                             Bw,
                             C_tmem[:, 0:BN],
                             transpose_B=True,
                             mbar=wbar,
                             clear_accum=True,
                             use_2cta=True)
            mma_issuer(A_s, W_s, SFA_s, SFW_s, C_tmem, loaded, consumed, tmem_full, ovl_free,
                       acc_free, wid)
        else:
          mma_issuer(A_s, W_s, SFA_s, SFW_s, C_tmem, loaded, consumed, tmem_full, ovl_free,
                     acc_free, wid)
      elif tx >= 128 and tx < 256:
        epilogue_role(C, Sc, Bias, C_tmem, Sv, Bv, tmem_full, ovl_free, acc_free, wid, crank, 0)
      elif NEPI == 2 and tx >= 256:
        epilogue_role(C, Sc, Bias, C_tmem, Sv, Bv, tmem_full, ovl_free, acc_free, wid, crank, 1)
      T.sync_threads()
      if clustered:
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
                  block_N: int = 256,
                  num_stages: int = 5,
                  raster: str = "n",
                  swizzle: int = 2,
                  cta2: bool = True,
                  cluster: int = 2,
                  a_policy: str | None = None,
                  w_policy: str | None = "evict_last",
                  out_policy: str | None = "evict_first",
                  workers: int | None = None,
                  tiled: bool | None = None,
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
                         raster=raster,
                         swizzle=swizzle,
                         cta2=cta2,
                         cluster=cluster,
                         a_policy=a_policy,
                         w_policy=w_policy,
                         out_policy=out_policy,
                         workers=workers,
                         tiled=tiled,
                         _debug=_debug)
  tiled = (K % 256 == 0) if tiled is None else tiled
  pol = {None: "x", "evict_first": "f", "evict_last": "l", "no_allocate": "n"}
  name = (f"svdq_tl_gemm_fp4_{M}x{N}x{K}_r{rank}of{R}_bn{block_N}_s{num_stages}_{raster}{swizzle}"
          f"_{'2cta' if cta2 else f'c{cluster}'}_p{pol[a_policy]}{pol[w_policy]}{pol[out_policy]}"
          f"{'_sc' if has_scale else ''}{'_b' if has_bias else ''}"
          f"{'_t' if tiled else '_rm'}{f'_w{workers}' if workers else ''}"
          f"{f'_dbg{_debug}' if _debug else ''}")
  return compile_prim(f, name, meta=dict(M=M, N=N, K=K, R=R, block_N=block_N, stages=num_stages))


__all__ = ["make_gemm_w4a4_fp4", "gemm_w4a4_fp4"]
