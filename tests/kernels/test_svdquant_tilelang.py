"""Tests of the TileLang tcgen05 SVDQuant W4A4 kernels (NVFP4 / INT4, SM100 family / Jetson Thor).

CPU tests cover the layout helpers; GPU tests are skipped unless TileLang is importable and the GPU
is an SM100-family device (compute capability 10.x / 11.x). Run from the repository root::

  PYTHONPATH=src python -m pytest -q tests/kernels/test_svdquant_tilelang.py
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from cache_dit.kernels._tilelang import _layouts as L
from cache_dit.kernels._tilelang import _reference as ref
from cache_dit.kernels._tilelang import is_tilelang_available


def _require_gpu():
  if not is_tilelang_available():
    pytest.skip("TileLang SVDQ kernels need tilelang and an SM100-family (tcgen05) GPU.")


# ----------------------------------------------------------------------------------------------
# CPU: layouts
# ----------------------------------------------------------------------------------------------
def test_sf_atoms_round_trip_and_cutlass_offsets() -> None:
  g = torch.Generator().manual_seed(0)
  rows, groups = 200, 12
  sf = torch.randint(0, 127, (rows, groups), generator=g).to(torch.uint8)
  flat = L.pack_sf_atoms(sf)
  assert flat.numel() == L.sf_atom_bytes(rows, groups * 16)
  assert torch.equal(L.unpack_sf_atoms(flat, rows, groups).view(torch.uint8), sf)
  # CUTLASS Sm1xxBlkScaledConfig 128x4 atom offset of (row 130, group 5)
  r, c = 130, 5
  off = (r // 128) * (groups * 128) + (c // 4) * 512 + 16 * (r % 32) + 4 * ((r // 32) % 4) + c % 4
  assert flat.view(torch.uint8)[off] == sf[r, c]


def test_e2m1_round_to_nearest_even() -> None:
  x = torch.tensor([0.0, 0.25, 0.26, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 7.0, -0.1, -3.2])
  codes = L.e2m1_encode_rn(x)
  vals = L.e2m1_decode(codes)
  expected = torch.tensor([0.0, 0.0, 0.5, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0, 6.0, -0.0, -3.0])
  assert torch.equal(vals, expected)
  assert int(codes[-2]) == 8  # negative values rounding to zero keep the sign bit


def test_nibble_pack_round_trip() -> None:
  codes = torch.randint(0, 16, (5, 64), dtype=torch.uint8)
  assert torch.equal(L.unpack_nibbles(L.pack_nibbles(codes)), codes)


def test_fold_lora_up_matches_unfolded_math() -> None:
  g = torch.Generator().manual_seed(1)
  up = torch.randn(256, 32, generator=g)
  wcs = torch.rand(256, generator=g) + 0.1
  wcs[3] = 0.0  # all-zero channel: clamped, the product stays exact
  folded, scale = L.fold_lora_up(up, wcs, alpha=1.0)
  assert folded.shape == (256, 64) and torch.all(folded[:, 32:] == 0)
  d = torch.randn(7, 32, generator=g)
  p = torch.randn(7, 256, generator=g)
  fused = scale[None, :] * (p * (wcs[None, :] / scale[None, :]) + d @ folded[:, :32].T)
  plain = p * wcs[None, :] + d @ up.T
  assert torch.allclose(fused, plain, rtol=1e-4, atol=1e-4)


def test_int4_native_pack_round_trip() -> None:
  from cache_dit.quantization.svdquant.packing import SVDQWeightPacker

  g = torch.Generator().manual_seed(2)
  n, k, r = 256, 512, 32
  codes = torch.randint(-8, 8, (n, k), generator=g, dtype=torch.int32)
  scales = (torch.rand(n, k // 64, generator=g) + 0.1).to(torch.bfloat16)
  pk = SVDQWeightPacker(bits=4)
  q = pk.pack_weight(codes.clone())
  ws = pk.pack_scale(scales, 64)
  up = torch.randn(n, r, generator=g).to(torch.bfloat16)
  down = torch.randn(r, k, generator=g).to(torch.bfloat16)
  vec_b = torch.randn(n, generator=g).to(torch.bfloat16)
  vec_s = (torch.rand(k, generator=g) + 0.5).to(torch.bfloat16)
  d = L.convert_svdq_int4_pack_to_tilelang(q, ws, pk.pack_lowrank_weight(up, down=False),
                                           pk.pack_lowrank_weight(down, down=True),
                                           pk.pack_scale(vec_b, -1), pk.pack_scale(vec_s, -1))
  unpacked = (L.unpack_nibbles(d["qweight"]).to(torch.int32) ^ 8) - 8
  assert torch.equal(unpacked, codes)
  assert torch.equal(d["wscales"], scales.T)
  assert torch.equal(d["proj_up"], up)
  assert torch.equal(d["proj_down"], down.T)
  assert torch.equal(d["bias"], vec_b) and torch.equal(d["smooth"], vec_s)


# ----------------------------------------------------------------------------------------------
# GPU: kernels
# ----------------------------------------------------------------------------------------------
def _rand_nvfp4(rows, k, g):
  codes = torch.randint(0, 16, (rows, k), generator=g).to(torch.uint8)
  sf = (torch.rand(rows, k // 16, generator=g) * 2 + 0.25).to(torch.float8_e4m3fn)
  return codes.cuda(), sf.cuda()


@pytest.mark.parametrize("m,k,rank,smooth", [(4096, 3072, 32, True), (300, 1152, 16, True),
                                             (77, 704, 0, False), (1000, 3072, 128, True)])
@pytest.mark.parametrize("fp4", [True, False])
def test_quantize_matches_reference(m, k, rank, smooth, fp4) -> None:
  _require_gpu()
  from cache_dit.kernels._tilelang.svdq import _quantize_impl, _rcp_smooth

  g = torch.Generator().manual_seed(3)
  x = (torch.randn(m, k, generator=g) * 2).to(torch.bfloat16).cuda()
  sm = (torch.rand(k, generator=g) * 1.5 + 0.5).to(torch.bfloat16).cuda() if smooth else None
  pd = (torch.randn(k, rank, generator=g) * 0.05).to(torch.bfloat16).cuda() if rank else None
  qa, asc, la = _quantize_impl(x, _rcp_smooth(sm, torch.bfloat16), pd.T.contiguous() if rank else None,
                               rank, L.rank_pad(rank), fp4, False)
  codes = L.unpack_nibbles(qa)
  if fp4:
    rc, rs = ref.quantize_nvfp4_ref(x, sm)
    ks = L.unpack_sf_atoms(asc, m, k // 16)
    assert (ks.view(torch.uint8) != rs.view(torch.uint8)).float().mean().item() == 0.0
    valid = (rs.float() > 0).repeat_interleave(16, dim=1)
    # rcp.approx vs IEEE division only differ at exact rounding boundaries
    assert ((codes != rc) & valid).float().mean().item() < 1e-3
  else:
    rc, rs = ref.quantize_int4_ref(x, sm)
    kc = ((codes.to(torch.int16) ^ 8) - 8).to(torch.int8)
    assert torch.equal(asc[:, :m].T, rs)
    assert (kc != rc).float().mean().item() < 2e-3
  if rank:
    lerr = ref.error_metrics(la[:, :rank], ref.lora_down_ref(x, pd))["rel_l2"]
    assert lerr < 2e-3


@pytest.mark.parametrize("m,n,k,rank", [(4096, 3072, 3072, 32), (1000, 3072, 3072, 128),
                                        (77, 1536, 1152, 16), (300, 640, 704, 48),
                                        (256, 3072, 3072, 0)])
@pytest.mark.parametrize("cfg", [
  dict(block_N=256, num_stages=4, group_size=2, column_major=False, cluster_m=True,
       w_evict_last=True, direct_store=True),
  dict(block_N=128, num_stages=4, group_size=1, column_major=True, cluster_m=False),
])
def test_nvfp4_gemm_matches_reference(m, n, k, rank, cfg) -> None:
  _require_gpu()
  from cache_dit.kernels._tilelang.svdq_nvfp4 import gemm_w4a4_fp4

  g = torch.Generator().manual_seed(4)
  ca, sa = _rand_nvfp4(m, k, g)
  cw, sw = _rand_nvfp4(n, k, g)
  rp = L.rank_pad(rank)
  la = (torch.randn(m, rank, generator=g) * 0.5).to(torch.bfloat16).cuda()
  lu = (torch.randn(n, rank, generator=g) * 0.5).to(torch.bfloat16).cuda()
  sc = (torch.rand(n, generator=g) + 0.5).cuda()
  bias = torch.randn(n, generator=g).to(torch.bfloat16).cuda()
  out = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
  kern = gemm_w4a4_fp4(m, n, k, rp, rank, True, True, **cfg)
  # Keep every operand alive across the launch (raw pointers do not hold references).
  ops = [L.pack_nibbles(ca), L.pack_sf_atoms(sa), L.pack_nibbles(cw), L.pack_sf_atoms(sw)]
  lora = [L.pad_rank(la, rp), L.pad_rank(lu, rp)] if rank else []
  kern(*[t.data_ptr() for t in ops], *([t.data_ptr() for t in lora] if rank else [0, 0]),
       sc.data_ptr(), bias.data_ptr(), out.data_ptr())
  torch.cuda.synchronize()
  y = ref.dequant_nvfp4(ca, sa) @ ref.dequant_nvfp4(cw, sw).T
  if rank:
    y = y + la.float() @ lu.float().T
  y = y * sc[None] + bias.float()[None]
  assert ref.error_metrics(out, y)["rel_l2"] < 5e-3


@pytest.mark.parametrize("m,n,k,rank,dtype", [(4096, 3072, 3072, 32, torch.bfloat16),
                                              (1000, 3072, 1152, 16, torch.float16),
                                              (300, 640, 704, 48, torch.bfloat16)])
def test_int4_gemm_matches_reference(m, n, k, rank, dtype) -> None:
  _require_gpu()
  from cache_dit.kernels._tilelang.svdq_int4 import gemm_w4a4_int4

  g = torch.Generator().manual_seed(5)
  qa = torch.randint(-8, 8, (m, k), generator=g).to(torch.int8)
  qw = torch.randint(-8, 8, (n, k), generator=g).to(torch.int8)
  sa = (torch.rand(m, k // 64, generator=g) * 0.02 + 0.005).to(dtype)
  sw = (torch.rand(n, k // 64, generator=g) * 0.02 + 0.005).to(dtype)
  m_pad = L.ceil_div(m, 128) * 128
  a_s = torch.zeros(k // 64, m_pad, dtype=dtype)
  a_s[:, :m] = sa.T
  rp = L.rank_pad(rank)
  la = (torch.randn(m, rank, generator=g) * 0.3).to(dtype)
  lu = (torch.randn(n, rank, generator=g) * 0.3).to(dtype)
  bias = torch.randn(n, generator=g).to(dtype)
  out = torch.empty(m, n, dtype=dtype, device="cuda")
  dname = "bfloat16" if dtype == torch.bfloat16 else "float16"
  kern = gemm_w4a4_int4(m, n, k, rp, rank, True, dname)
  tensors = [
    L.pack_nibbles((qa.to(torch.int16) & 0xF).to(torch.uint8)).cuda(), a_s.cuda(),
    L.pack_nibbles((qw.to(torch.int16) & 0xF).to(torch.uint8)).cuda(), sw.T.contiguous().cuda(),
    L.pad_rank(la, rp).cuda(), L.pad_rank(lu, rp).cuda(), bias.cuda()
  ]
  kern(*[t.data_ptr() for t in tensors], out.data_ptr())
  torch.cuda.synchronize()
  y = ref.svdq_gemm_ref(ref.dequant_int4(qa.float(), sa), ref.dequant_int4(qw.float(), sw), la, lu,
                        bias)
  assert ref.error_metrics(out, y.cuda())["rel_l2"] < 5e-3


# ----------------------------------------------------------------------------------------------
# GPU: SVDQW4A4Linear(runtime_kernel="tilelang")
# ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("precision", ["nvfp4", "int4"])
def test_svdq_linear_tilelang_runtime(precision) -> None:
  _require_gpu()
  from cache_dit.quantization.svdquant import SVDQW4A4Linear, quantize_linear_svdq_w4a4

  torch.manual_seed(6)
  k, n, rank = 1152, 768, 32
  lin = nn.Linear(k, n, bias=True).cuda().to(torch.bfloat16)
  sd = quantize_linear_svdq_w4a4(lin,
                                 torch.randn(128, k, device="cuda", dtype=torch.bfloat16),
                                 rank=rank,
                                 precision=precision,
                                 torch_dtype=torch.bfloat16,
                                 device="cuda",
                                 return_state_dict=True)
  mod = SVDQW4A4Linear(k,
                       n,
                       rank=rank,
                       bias=True,
                       precision=precision,
                       runtime_kernel="tilelang",
                       torch_dtype=torch.bfloat16,
                       device="cuda")
  mod.load_state_dict(sd)
  assert mod.lora_layout == "row_major"
  x = torch.randn(3, 111, k, device="cuda", dtype=torch.bfloat16)
  with torch.no_grad():
    y = mod(x)
    y_bf = lin(x)
  assert y.shape == (3, 111, n)
  # quantization error vs the BF16 layer stays at the level of the format
  assert ref.error_metrics(y, y_bf)["cosine"] > 0.98
  if precision == "int4":
    nat = SVDQW4A4Linear(k, n, rank=rank, bias=True, precision="int4", torch_dtype=torch.bfloat16,
                         device="cuda")
    nat.load_state_dict(sd)
    with torch.no_grad():
      assert ref.error_metrics(y, nat(x))["rel_l2"] < 3e-2


@pytest.mark.parametrize("precision", ["nvfp4", "int4"])
def test_svdq_quantizer_creates_tilelang_runtime(precision) -> None:
  _require_gpu()
  import cache_dit
  from cache_dit import QuantizeConfig

  torch.manual_seed(7)
  k, n = 256, 256
  lin = nn.Linear(k, n, bias=True, device="cuda", dtype=torch.bfloat16)
  x = torch.randn(17, k, device="cuda", dtype=torch.bfloat16)
  with torch.no_grad():
    expected = lin(x)
    config = QuantizeConfig(
      quant_type=f"svdq_{precision}_r32_dq",
      regional_quantize=False,
      svdq_kwargs={"runtime_kernel": "tilelang", "lora_layout": "row_major"},
    )
    mod = cache_dit.quantize(lin, config)
    y = mod(x)
  assert y.shape == expected.shape
  assert ref.error_metrics(y, expected)["cosine"] > 0.98
