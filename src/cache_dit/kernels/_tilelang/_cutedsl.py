"""CuTeDSL-backend versions of the inline helpers of :mod:`._ptx` (TileLang ``cutedsl`` target).

TileLang's CuTeDSL backend lowers the *same* TileLang programs as the CUDA backend (both share the
CUDA lowering pipeline) but emits CuTe DSL Python instead of CUDA C++, so the ``T.import_source``
C++ helpers of :mod:`._ptx` do not exist there: every ``T.call_extern("handle", "svdq_tl_...")``
becomes a plain Python call ``svdq_tl_...(template_args..., args...)`` in the generated module.
This module provides those functions. Each one emits the same PTX as its C++ counterpart (same
instructions, same rounding modes, same memory access widths), so a CUDA-vs-CuTeDSL comparison
measures the two code generators on identical programs.

:func:`compile_prim_cutedsl` compiles a PrimFunc for the CuTeDSL backend and injects the helpers
into the generated module. Requirements: ``nvidia-cutlass-dsl >= 4.7`` and, on Jetson Thor, the
``sm_110a`` TMA whitelist patch applied by :func:`apply_thor_compat`.
"""

from __future__ import annotations

import hashlib
import inspect
import threading

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32

_LOCK = threading.Lock()
_THOR_COMPAT: set[str] = set()


def apply_thor_compat(remote_arrive_cta_scope: bool = True) -> None:
  """In-process fixes that TileLang 0.1.15's CuTeDSL backend needs for these kernels on Thor.

  * ``tilelang/contrib/cutedsl/cpasync.py`` whitelists ``sm_110`` but the backend compiles Thor
    kernels for ``sm_110a`` (the architecture-specific target tcgen05 needs): accept it.
  * pointer-valued buffers (``T.make_tensor_from_addr``) are dereferenced as ``.iterator``.
  * ``remote_arrive_cta_scope``: peer-CTA mbarrier arrives use CTA-scope release like the CUDA
    backend. The CuTe DSL default (cluster scope) puts a GPU-scope MEMBAR before every arrive and
    makes the 2-CTA GEMM ~30 % slower. Pass ``False`` (before the first call) to keep the default.
  """

  import tilelang.contrib.cutedsl.cpasync as cpasync

  if "arch" not in _THOR_COMPAT:
    original = cpasync.check_value_in

    def check_value_in(value, allowed, name):
      if value == "sm_110a" and "sm_110" in allowed:
        return None
      return original(value, allowed, name)

    cpasync.check_value_in = check_value_in
    if "sm_110a" not in cpasync._TMA_ARCHES:
      cpasync._TMA_ARCHES.append("sm_110a")
    # TileLang's CuTeDSL codegen binds a ``T.make_tensor_from_addr`` buffer to a bare pointer but
    # still dereferences it as ``buf.iterator`` (the GEMM's TMEM-allocation witness hits this).
    from cutlass.cute.core import _Pointer

    if not hasattr(_Pointer, "iterator"):
      _Pointer.iterator = property(lambda self: self)
    _THOR_COMPAT.add("arch")
  if remote_arrive_cta_scope and "arrive" not in _THOR_COMPAT:
    _patch_remote_arrive(cpasync)
    _THOR_COMPAT.add("arrive")


def _patch_remote_arrive(cpasync) -> None:

  # Remote (peer-CTA) mbarrier arrive: the CuTe DSL primitive defaults to
  # ``mbarrier.arrive.release.cluster.shared::cluster`` (a GPU-scope MEMBAR before every arrive),
  # TileLang's CUDA backend and CUTLASS's ClusterBarrier::arrive(cta_id) emit
  # ``mbarrier.arrive.shared::cluster`` (release at CTA scope). Emit the latter.
  import tilelang.contrib.cutedsl as tl_cutedsl
  from cutlass import Int32 as _I32
  from cutlass.cutlass_dsl import dsl_user_op
  from cutlass.experimental import primitives as prims

  @dsl_user_op
  def mbarrier_arrive(mbar_ptr, cta_id=None, *, loc=None, ip=None):
    if cta_id is None:
      prims.mbarrier_arrive(mbar_ptr, loc=loc, ip=ip)
      return
    remote = prims.mapa(mbar_ptr, _I32(cta_id), loc=loc, ip=ip)
    prims.mbarrier_arrive(remote, scope=prims.MemScope.CTA, loc=loc, ip=ip)

  cpasync.mbarrier_arrive = mbarrier_arrive
  tl_cutedsl.mbarrier_arrive = mbarrier_arrive


# ----------------------------------------------------------------------------------------------
# Inline PTX plumbing
# ----------------------------------------------------------------------------------------------
def _asm(outs, ins, ptx: str, cons: str):
  """``asm volatile`` with ``outs`` (MLIR result types) and ``ins`` (MLIR values)."""

  from cutlass._mlir.dialects import llvm

  res = None if not outs else (outs[0] if len(outs) == 1 else llvm.StructType.get_literal(outs))
  r = llvm.inline_asm(res,
                      ins,
                      ptx,
                      cons,
                      has_side_effects=True,
                      is_align_stack=False,
                      asm_dialect=llvm.AsmDialect.AD_ATT)
  if not outs:
    return []
  if len(outs) == 1:
    return [r]
  return [llvm.extractvalue(outs[i], r, [i]) for i in range(len(outs))]


def _i32(x):
  """MLIR ``i32`` value of a Python int / bool or a CuTe DSL integer."""

  if isinstance(x, bool):
    x = int(x)
  return Int32(x).ir_value()


def _smem(p):
  """32-bit shared-memory address of a CuTe DSL shared pointer."""

  return _i32(p.toint())


def _tmem_base(tmem):
  """TMEM base address held in the 1-element shared tensor written by ``tcgen05.alloc``."""

  return tmem[0]


def _f32_of(v):
  from cutlass._mlir.dialects import arith

  return Float32(arith.bitcast(Float32.mlir_type, v))


# ----------------------------------------------------------------------------------------------
# GEMM helpers (see MMA_HELPERS in _ptx.py)
# ----------------------------------------------------------------------------------------------
_SF_DESC_HI = 8 | (1 << 14)  # SBO 128 B, version 1, SWIZZLE_NONE (tl::make_sf_smem_desc)
_OP_DESC_HI = 64 | (1 << 14) | (2 << 29)  # SBO 1024 B, version 1, SWIZZLE_128B
_OP_DESC_LBO = 1 << 16  # LBO = 1 (16 B), as tl::initialize_tcgen05_descriptor(d, p, 1, 64, 0, 0, 2)


def _nvfp4_stage_ptx(group: int, nb: int, nmma: int, copy_sf: bool) -> str:
  # $0 tmem base, $1 c_col, $2 a, $3 b, $4 idesc, $5 sf_col, $6 sfa, $7 sfb, $8 acc0
  L = [
    "{", ".reg .pred E, P;", ".reg .b32 sf0, d, t, lo, hi, la, lb, ac;", ".reg .b64 ds, da, db;",
    "elect.sync _|E, 0xffffffff;", "add.u32 sf0, $0, $5;", "add.u32 d, $0, $1;"
  ]
  if copy_sf:
    L.append(f"mov.b32 hi, {_SF_DESC_HI};")
    for m in range(nmma):
      L += [
        f"add.u32 t, $6, {m * 512};", "shr.u32 lo, t, 4;", "and.b32 lo, lo, 16383;",
        "mov.b64 ds, {lo, hi};", f"add.u32 t, sf0, {m * 4};",
        f"@E tcgen05.cp.cta_group::{group}.32x128b.warpx4 [t], ds;"
      ]
      for i in range(nb):
        col = 16 + m * 8 + i * 4 if group == 2 else 16 + m * 4 * nb + i * 4
        L += [
          f"add.u32 t, $7, {(i * nmma + m) * 512};", "shr.u32 lo, t, 4;", "and.b32 lo, lo, 16383;",
          "mov.b64 ds, {lo, hi};", f"add.u32 t, sf0, {col};",
          f"@E tcgen05.cp.cta_group::{group}.32x128b.warpx4 [t], ds;"
        ]
  L += [
    f"mov.b32 hi, {_OP_DESC_HI};", "shr.u32 la, $2, 4;", "and.b32 la, la, 16383;",
    f"or.b32 la, la, {_OP_DESC_LBO};", "shr.u32 lb, $3, 4;", "and.b32 lb, lb, 16383;",
    f"or.b32 lb, lb, {_OP_DESC_LBO};"
  ]
  for m in range(nmma):
    sfb = 16 + m * 8 if group == 2 else 16 + m * 4 * nb
    L += [
      f"add.u32 t, la, {2 * m};", "mov.b64 da, {t, hi};", f"add.u32 t, lb, {2 * m};",
      "mov.b64 db, {t, hi};", "mov.b32 ac, $8;" if m == 0 else "mov.b32 ac, 1;",
      "setp.ne.b32 P, ac, 0;", f"add.u32 t, sf0, {m * 4};", f"add.u32 lo, sf0, {sfb};",
      f"@E tcgen05.mma.cta_group::{group}.kind::mxf4nvf4.block_scale.block16 [d], da, db, $4, [t], [lo], P;"
    ]
  L.append("}")
  return "\n".join(L)


def _f16_stage_ptx(group: int) -> str:
  # $0 tmem base, $1 c_col, $2 a, $3 b, $4 idesc, $5 n_k16, $6 acc0
  L = [
    "{", ".reg .pred E, P, Q;", ".reg .b32 d, t, hi, la, lb, ac;", ".reg .b64 da, db;",
    "elect.sync _|E, 0xffffffff;", "add.u32 d, $0, $1;", f"mov.b32 hi, {_OP_DESC_HI};",
    "shr.u32 la, $2, 4;", "and.b32 la, la, 16383;", f"or.b32 la, la, {_OP_DESC_LBO};",
    "shr.u32 lb, $3, 4;", "and.b32 lb, lb, 16383;", f"or.b32 lb, lb, {_OP_DESC_LBO};"
  ]
  for m in range(4):
    L += [
      f"add.u32 t, la, {2 * m};", "mov.b64 da, {t, hi};", f"add.u32 t, lb, {2 * m};",
      "mov.b64 db, {t, hi};", "mov.b32 ac, $6;" if m == 0 else "mov.b32 ac, 1;",
      "setp.ne.b32 P, ac, 0;", f"mov.b32 t, {m};", "setp.lt.s32 Q, t, $5;", "and.pred Q, Q, E;",
      f"@Q tcgen05.mma.cta_group::{group}.kind::f16 [d], da, db, $4, P;"
    ]
  L.append("}")
  return "\n".join(L)


def svdq_tl_nvfp4_stage(NB, NMMA, COPY_SF, tmem, c_col, a, b, idesc, sf_col, sfa, sfb, acc0):
  ins = [
    _i32(_tmem_base(tmem)),
    _i32(c_col),
    _smem(a),
    _smem(b),
    _i32(idesc),
    _i32(sf_col),
    _smem(sfa),
    _smem(sfb),
    _i32(acc0)
  ]
  _asm([], ins, _nvfp4_stage_ptx(1, int(NB), int(NMMA), bool(COPY_SF)), "r," * 9 + "~{memory}")


def svdq_tl_nvfp4_stage_2cta(NMMA, tmem, c_col, a, b, idesc, sf_col, sfa, sfb, acc0):
  ins = [
    _i32(_tmem_base(tmem)),
    _i32(c_col),
    _smem(a),
    _smem(b),
    _i32(idesc),
    _i32(sf_col),
    _smem(sfa),
    _smem(sfb),
    _i32(acc0)
  ]
  _asm([], ins, _nvfp4_stage_ptx(2, 2, int(NMMA), True), "r," * 9 + "~{memory}")


def svdq_tl_f16_stage(tmem, c_col, a, b, idesc, n_k16, acc0):
  ins = [
    _i32(_tmem_base(tmem)),
    _i32(c_col),
    _smem(a),
    _smem(b),
    _i32(idesc),
    _i32(n_k16),
    _i32(acc0)
  ]
  _asm([], ins, _f16_stage_ptx(1), "r," * 7 + "~{memory}")


def svdq_tl_f16_stage_2cta(tmem, c_col, a, b, idesc, n_k16, acc0):
  ins = [
    _i32(_tmem_base(tmem)),
    _i32(c_col),
    _smem(a),
    _smem(b),
    _i32(idesc),
    _i32(n_k16),
    _i32(acc0)
  ]
  _asm([], ins, _f16_stage_ptx(2), "r," * 7 + "~{memory}")


def svdq_tl_commit_mc(bar, mask):
  _asm([], [_smem(bar), _i32(mask)],
       "{\n.reg .pred E;\n.reg .b16 m;\nelect.sync _|E, 0xffffffff;\ncvt.u16.u32 m, $1;\n"
       "@E tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64"
       " [$0], m;\n}", "r,r,~{memory}")


def _tmem_ld32(taddr):
  regs = ", ".join(f"${i}" for i in range(32))
  return _asm([Int32.mlir_type] * 32, [taddr],
              f"tcgen05.ld.sync.aligned.32x32b.x32.b32 {{{regs}}}, [$32];", "=r," * 32 + "r")


def _epi_word_ptx(scale: bool, bias: bool, i: int) -> str:
  # $0 out word, $1 x bits, $2 y bits, $3 sv smem addr, $4 bv smem addr
  L = [
    "{", ".reg .f32 x, y, sx, sy, bx, by;", ".reg .b32 w, t;", "mov.b32 x, $1;", "mov.b32 y, $2;"
  ]
  if bias:
    L += [
      f"ld.shared.b32 w, [$4+{4 * i}];", "shl.b32 t, w, 16;", "mov.b32 bx, t;",
      "and.b32 t, w, -65536;", "mov.b32 by, t;"
    ]
  if scale:
    L.append(f"ld.shared.v2.f32 {{sx, sy}}, [$3+{8 * i}];")
    if bias:
      L += ["fma.rn.ftz.f32 x, x, sx, bx;", "fma.rn.ftz.f32 y, y, sy, by;"]
    else:
      L += ["mul.ftz.f32 x, x, sx;", "mul.ftz.f32 y, y, sy;"]
  elif bias:
    L += ["add.ftz.f32 x, x, bx;", "add.ftz.f32 y, y, by;"]
  L += ["cvt.rn.bf16x2.f32 $0, y, x;", "}"]
  return "\n".join(L)


_STORE_OP = {
  0: "st.global.v8.b32",
  1: "st.global.L1::no_allocate.L2::evict_first.v8.b32",
  2: "st.global.L1::no_allocate.v8.b32",
}


def svdq_tl_epi64(SCALE, BIAS, POL, tmem, col, sv, bv, dst, store):
  i32 = Int32.mlir_type
  t0 = Int32(_tmem_base(tmem)) + Int32(col)
  r = _tmem_ld32(t0.ir_value()) + _tmem_ld32((t0 + 32).ir_value())
  _asm([], [], "tcgen05.wait::ld.sync.aligned;", "~{memory}")
  sva, bva = _smem(sv), _smem(bv)
  words = []
  for i in range(32):
    words += _asm([i32], [r[2 * i], r[2 * i + 1], sva, bva],
                  _epi_word_ptx(bool(SCALE), bool(BIAS), i), "=r,r,r,r,r")
  op = _STORE_OP[int(POL)]
  st = ["{", ".reg .pred p;", "setp.ne.b32 p, $33, 0;"]
  for j in range(4):
    regs = ", ".join(f"${1 + 8 * j + k}" for k in range(8))
    st.append(f"@p {op} [$0+{32 * j}], {{{regs}}};")
  st.append("}")
  _asm([], [dst.llvm_ptr] + words + [_i32(store)], "\n".join(st), "l," + "r," * 33 + "~{memory}")


# ----------------------------------------------------------------------------------------------
# Producer helpers (see QUANT_HELPERS in _ptx.py)
# ----------------------------------------------------------------------------------------------
def _quant_block_ptx(smooth: bool) -> list[str]:
  # Registers in scope: row = $0, r7 = $1, rsa = $2. Produces c0..c7 and sfw.
  L = ["mov.b32 sfw, 0;"]
  for b in range(4):
    for half in range(2):
      j = 2 * b + half
      w = ", ".join(f"w{4 * half + k}" for k in range(4))
      L += [
        f"xor.b32 a, $1, {j};", "shl.b32 a, a, 4;", "add.u32 a, a, $0;",
        f"ld.shared.v4.b32 {{{w}}}, [a];"
      ]
    for i in range(8):
      L += [
        f"shl.b32 t, w{i}, 16;", f"mov.b32 v{2 * i}, t;", f"and.b32 t, w{i}, -65536;",
        f"mov.b32 v{2 * i + 1}, t;"
      ]
    if smooth:
      for i in range(4):
        L.append(f"ld.shared.v4.f32 {{s0, s1, s2, s3}}, [$2+{(16 * b + 4 * i) * 4}];")
        for jj in range(4):
          k = 4 * i + jj
          L += [
            f"mul.ftz.f32 v{k}, v{k}, s{jj};", f"cvt.rn.bf16.f32 hb, v{k};",
            f"cvt.f32.bf16 v{k}, hb;"
          ]
    L.append("mov.f32 amax, 0f00000000;")
    for i in range(16):
      L += [f"abs.ftz.f32 q0, v{i};", "max.ftz.f32 amax, amax, q0;"]
    L += [
      "mul.ftz.f32 sc, amax, 0f3E2AAAAB;", "min.ftz.f32 sc, sc, 0f43E00000;",
      "rcp.approx.ftz.f32 rsc, sc;"
    ]
    for hh in range(2):
      c = f"c{2 * b + hh}"
      L.append(f"mov.b32 {c}, 0;")
      for p in range(4):
        lo = 8 * hh + 2 * p
        L += [
          f"mul.ftz.f32 q0, v{lo}, rsc;", f"mul.ftz.f32 q1, v{lo + 1}, rsc;",
          "cvt.rn.satfinite.e2m1x2.f32 e, q1, q0;", "cvt.u32.u8 u, e;"
        ]
        if p:
          L.append(f"shl.b32 u, u, {8 * p};")
        L.append(f"or.b32 {c}, {c}, u;")
    L += [
      "mov.f32 q0, 0f00000000;", "cvt.rn.satfinite.e4m3x2.f32 hb, q0, sc;", "cvt.u32.u16 u, hb;",
      "and.b32 u, u, 255;"
    ]
    if b:
      L.append(f"shl.b32 u, u, {8 * b};")
    L.append("or.b32 sfw, sfw, u;")
  return L


_QUANT_REGS = [
  ".reg .pred Z;", ".reg .b32 a, t, u, sfw, w<8>, c<8>;",
  ".reg .f32 v<16>, s<4>, q0, q1, amax, sc, rsc;", ".reg .b16 hb;", ".reg .b8 e;"
]


def _quant_st_ptx(smooth: bool) -> str:
  # $0 row, $1 r7, $2 rsa, $3 qs row, $4 h, $5 sf_slot, $6 store
  L = ["{"] + _QUANT_REGS + _quant_block_ptx(smooth)
  L += ["setp.eq.b32 Z, $6, 0;"] + [f"@Z mov.b32 c{i}, 0;"
                                    for i in range(8)] + ["@Z mov.b32 sfw, 0;"]
  L += [
    "shl.b32 a, $4, 1;", "xor.b32 a, a, $1;", "shl.b32 a, a, 4;", "add.u32 a, a, $3;",
    "st.shared.v4.b32 [a], {c0, c1, c2, c3};", "shl.b32 a, $4, 1;", "add.u32 a, a, 1;",
    "xor.b32 a, a, $1;", "shl.b32 a, a, 4;", "add.u32 a, a, $3;",
    "st.shared.v4.b32 [a], {c4, c5, c6, c7};", "st.shared.b32 [$5], sfw;", "}"
  ]
  return "\n".join(L)


def _quant_gmem_ptx(smooth: bool) -> str:
  # $0 row, $1 r7, $2 rsa, $3 q_dst (u64), $4 sf_dst (u64), $5 store
  L = ["{"] + _QUANT_REGS + _quant_block_ptx(smooth)
  L += [
    "and.b32 t, $5, 1;", "setp.ne.b32 Z, t, 0;", "@Z st.global.v4.b32 [$3], {c0, c1, c2, c3};",
    "@Z st.global.v4.b32 [$3+16], {c4, c5, c6, c7};", "@!Z mov.b32 sfw, 0;", "and.b32 t, $5, 2;",
    "setp.ne.b32 Z, t, 0;", "@Z st.global.b32 [$4], sfw;", "}"
  ]
  return "\n".join(L)


def svdq_tl_quant_row64_st(SMOOTH, box, rs, r, h, q_stage, sf_slot, store):
  r = Int32(r)
  row = Int32(box.toint()) + r * 128
  qs = Int32(q_stage.toint()) + r * 128
  rsa = _smem(rs) if SMOOTH else _i32(0)
  ins = [
    row.ir_value(), (r & 7).ir_value(), rsa,
    qs.ir_value(),
    _i32(h),
    _smem(sf_slot),
    _i32(store)
  ]
  _asm([], ins, _quant_st_ptx(bool(SMOOTH)), "r," * 7 + "~{memory}")


def svdq_tl_quant_row64(SMOOTH, box, rs, r, q_dst, sf_dst, store):
  r = Int32(r)
  row = Int32(box.toint()) + r * 128
  rsa = _smem(rs) if SMOOTH else _i32(0)
  ins = [row.ir_value(), (r & 7).ir_value(), rsa, q_dst.llvm_ptr, sf_dst.llvm_ptr, _i32(store)]
  _asm([], ins, _quant_gmem_ptx(bool(SMOOTH)), "r,r,r,l,l,r,~{memory}")


def svdq_tl_warp_arrive(bar):
  _asm([], [_smem(bar)], "{\n.reg .pred p;\n.reg .b32 l;\nbar.warp.sync -1;\nmov.u32 l, %laneid;\n"
       "setp.eq.u32 p, l, 0;\n@p mbarrier.arrive.shared::cta.b64 _, [$0];\n}", "r,~{memory}")


def svdq_tl_fence_async_smem():
  _asm([], [], "fence.proxy.async.shared::cta;", "~{memory}")


def _tmem_ld16(taddr):
  regs = ", ".join(f"${i}" for i in range(16))
  return _asm([Int32.mlir_type] * 16, [taddr],
              f"tcgen05.ld.sync.aligned.32x32b.x16.b32 {{{regs}}}, [$16];", "=r," * 16 + "r")


@cute.jit
def _lora_finish_body(RANK: cutlass.Constexpr[int], RD: cutlass.Constexpr[int],
                      BAR: cutlass.Constexpr[int], tmem, col: Int32, j: Int32, n: Int32,
                      row_valid: Int32, d_row, part_base, part_stride: Int32, counter, flag):
  tid, _, _ = cute.arch.thread_idx()
  t = tid & 127
  base = Int32(tmem[0]) + col
  acc = cute.make_rmem_tensor((RANK, ), Float32)
  for c in cutlass.range_constexpr(RANK // 16):
    vals = _tmem_ld16((base + c * 16).ir_value())
    for i in cutlass.range_constexpr(16):
      acc[c * 16 + i] = _f32_of(vals[i])
  _asm([], [], "tcgen05.wait::ld.sync.aligned;", "~{memory}")
  do_store = row_valid
  if n > 1:
    mine = part_base + (j * part_stride + t * RANK)
    for c in cutlass.range_constexpr(RANK // 4):
      _asm([], [mine.llvm_ptr] + [acc[c * 4 + k].ir_value() for k in range(4)],
           f"st.global.v4.f32 [$0+{16 * c}], {{$1, $2, $3, $4}};", "l,f,f,f,f,~{memory}")
    _asm([], [], f"membar.gl;\nbar.sync {BAR}, 128;", "~{memory}")
    flag_t = cute.make_tensor(flag, (1, ))
    if t == 0:
      old = Int32(
        _asm([Int32.mlir_type], [counter.llvm_ptr], "atom.global.add.u32 $0, [$1], 1;",
             "=r,l,~{memory}")[0])
      flag_t[0] = Int32(1) if old == n - 1 else Int32(0)
    _asm([], [], f"bar.sync {BAR}, 128;", "~{memory}")
    if flag_t[0] == 0:
      do_store = Int32(0)
    else:
      _asm([], [], "membar.gl;", "~{memory}")
      acc_sum = cute.make_rmem_tensor((RANK, ), Float32)
      for c in cutlass.range_constexpr(RANK):
        acc_sum[c] = Float32(0.0)
      for jj in range(n):
        if jj == j:
          for c in cutlass.range_constexpr(RANK):
            acc_sum[c] = acc_sum[c] + acc[c]
        else:
          other = part_base + (jj * part_stride + t * RANK)
          for c in cutlass.range_constexpr(RANK // 4):
            v = _asm([Float32.mlir_type] * 4, [other.llvm_ptr],
                     f"ld.global.cg.v4.f32 {{$0, $1, $2, $3}}, [$4+{16 * c}];", "=f,=f,=f,=f,l")
            for k in cutlass.range_constexpr(4):
              acc_sum[c * 4 + k] = acc_sum[c * 4 + k] + Float32(v[k])
      for c in cutlass.range_constexpr(RANK):
        acc[c] = acc_sum[c]
      if t == 0:
        cnt_t = cute.make_tensor(counter, (1, ))
        cnt_t[0] = Int32(0)
  if do_store != 0:
    for c in cutlass.range_constexpr(RD // 8):
      ws = []
      for i in cutlass.range_constexpr(4):
        cc = c * 8 + 2 * i
        x = acc[cc].ir_value() if cc < RANK else Float32(0.0).ir_value()
        y = acc[cc + 1].ir_value() if cc + 1 < RANK else Float32(0.0).ir_value()
        ws += _asm([Int32.mlir_type], [x, y], "cvt.rn.bf16x2.f32 $0, $2, $1;", "=r,f,f")
      _asm([], [d_row.llvm_ptr] + ws, f"st.global.v4.b32 [$0+{16 * c}], {{$1, $2, $3, $4}};",
           "l,r,r,r,r,~{memory}")


def svdq_tl_lora_finish(RANK, RD, tmem, col, j, n, row_valid, d_row, part_base, part_stride,
                        counter, flag, bar_id):
  _lora_finish_body(int(RANK), int(RD), int(bar_id), tmem, Int32(col), Int32(j), Int32(n),
                    Int32(row_valid), d_row, part_base, Int32(part_stride), counter, flag)


HELPERS = {
  name: fn
  for name, fn in globals().items() if name.startswith("svdq_tl_") and callable(fn)
}


def helpers_digest() -> str:
  """Hash of this module's source (part of the kernel cache key: cached cubins embed the helpers)."""

  import sys

  return hashlib.sha1(inspect.getsource(sys.modules[__name__]).encode()).hexdigest()[:16]


# ----------------------------------------------------------------------------------------------
# Compile / launch
# ----------------------------------------------------------------------------------------------
class CuteDSLKernel:
  """A TileLang kernel compiled by the CuTeDSL backend; called with torch tensors.

  The CuTeDSL launcher takes ``tvm_ffi`` tensor views (it reads ``data_ptr()``), so every ``T.ptr``
  parameter is passed as a CUDA tensor whose dtype matches the ``T.make_tensor`` dtype the kernel
  declares for it (pointer arithmetic on non-TMA parameters uses that element type). Launches go
  to the current PyTorch stream and are capturable by CUDA graphs.
  """

  __slots__ = ("name", "kernel", "meta")

  def __init__(self, name: str, kernel, meta: dict | None = None) -> None:
    self.name = name
    self.kernel = kernel
    self.meta = meta or {}

  def __call__(self, *tensors: torch.Tensor) -> None:
    self.kernel(*tensors)

  @property
  def source(self) -> str:
    return self.kernel.get_kernel_source()


def compile_prim_cutedsl(prim_func,
                         name: str,
                         *,
                         pass_configs: dict | None = None,
                         pdl_launch: bool = True,
                         remote_arrive_cta_scope: bool = True,
                         meta: dict | None = None) -> CuteDSLKernel:
  """Compile ``prim_func`` with TileLang's CuTeDSL backend and inject the helpers.

  :param pdl_launch: Launch non-clustered kernels with ``programmaticStreamSerializationAllowed``
    like TileLang's CUDA backend does for every kernel (the CuTeDSL launcher sets it only for
    clustered kernels and kernels that call ``T.pdl_sync``). Keeps the launch policy identical
    across the two backends.
  :param remote_arrive_cta_scope: See :func:`apply_thor_compat` (process-wide once applied).
  """

  import tilelang
  from tilelang.jit.adapter.cutedsl import wrapper as cutedsl_wrapper

  from ._compile import DEFAULT_PASS_CONFIGS

  apply_thor_compat(remote_arrive_cta_scope=remote_arrive_cta_scope)
  cfg = dict(DEFAULT_PASS_CONFIGS)
  if pass_configs:
    cfg.update(pass_configs)
  # The helpers and the launch policy are baked into the cached artifacts: key the cache on them.
  prim_func = prim_func.with_attr("svdq_cutedsl_helpers", helpers_digest())
  prim_func = prim_func.with_attr("svdq_cutedsl_launch", "pdl" if pdl_launch else "plain")
  prim_func = prim_func.with_attr("svdq_cutedsl_arrive", "arrive" in _THOR_COMPAT)
  with _LOCK:
    plain = cutedsl_wrapper.CPP_KERNEL_LAUNCH_TEMPLATE
    if pdl_launch:
      cutedsl_wrapper.CPP_KERNEL_LAUNCH_TEMPLATE = cutedsl_wrapper.CPP_PDL_KERNEL_LAUNCH_TEMPLATE
    try:
      kernel = tilelang.compile(prim_func,
                                out_idx=None,
                                target="cutedsl",
                                execution_backend="cutedsl",
                                pass_configs=cfg)
    finally:
      cutedsl_wrapper.CPP_KERNEL_LAUNCH_TEMPLATE = plain
  for helper_name, fn in HELPERS.items():
    setattr(kernel.adapter.pymodule, helper_name, fn)
  return CuteDSLKernel(name, kernel, meta)


__all__ = [
  "apply_thor_compat", "compile_prim_cutedsl", "CuteDSLKernel", "HELPERS", "helpers_digest"
]
