"""Tests of the TileLang tcgen05 SVDQuant W4A4 NVFP4 kernels (SM100 family / Jetson Thor).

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


def test_tile_codes_round_trip() -> None:
  codes = torch.randint(0, 256, (300, 384), dtype=torch.uint8)  # K = 768
  tiled = L.tile_codes(codes)
  assert tiled.shape == (384, 384)
  assert torch.equal(L.untile_codes(tiled, 300), codes)
  # tile (row block 1, stage 2) is one contiguous 16 KB chunk
  chunk = tiled.view(-1)[(1 * 3 + 2) * 128 * 128:(1 * 3 + 3) * 128 * 128].view(128, 128)
  assert torch.equal(chunk, codes[128:256, 256:384])
  last = tiled.view(-1)[(2 * 3 + 0) * 128 * 128:(2 * 3 + 1) * 128 * 128].view(128, 128)
  assert torch.equal(last[:44], codes[256:300, 0:128]) and bool((last[44:] == 0).all())


def test_producer_partition_covers_every_unit_once() -> None:
  from cache_dit.kernels._tilelang.svdq_quant import unit_partition

  for m, k, workers in [(4096, 3072, 20), (1000, 704, 20), (77, 192, 20), (300, 12288, 7)]:
    units, ku, maxc = unit_partition(m, k, workers)
    p = min(workers, units)
    ranges = [((w * units) // p, ((w + 1) * units) // p) for w in range(p)]
    assert ranges[0][0] == 0 and ranges[-1][1] == units
    assert all(a[1] == b[0] for a, b in zip(ranges, ranges[1:]))
    assert 1 <= maxc <= p and ku == -(-k // 256)


# ----------------------------------------------------------------------------------------------
# GPU: kernels
# ----------------------------------------------------------------------------------------------
def _codes(c):
  """Nibble codes -> the GEMM's code layout (tiled when K % 256 == 0)."""
  packed = L.pack_nibbles(c)
  return L.tile_codes(packed) if L.codes_tiled(c.shape[1]) else packed


def _rand_nvfp4(rows, k, g):
  codes = torch.randint(0, 16, (rows, k), generator=g).to(torch.uint8)
  sf = (torch.rand(rows, k // 16, generator=g) * 2 + 0.25).to(torch.float8_e4m3fn)
  return codes.cuda(), sf.cuda()


@pytest.mark.parametrize("m,k,rank,smooth", [(4096, 3072, 32, True), (300, 1152, 16, True),
                                             (77, 704, 0, False), (1000, 3072, 128, True),
                                             (256, 192, 48, True), (4096, 12288, 32, True)])
def test_quantize_matches_reference(m, k, rank, smooth) -> None:
  _require_gpu()
  from cache_dit.kernels._tilelang.svdq import _quantize_impl, _rcp_smooth

  g = torch.Generator().manual_seed(3)
  x = (torch.randn(m, k, generator=g) * 2).to(torch.bfloat16).cuda()
  sm = (torch.rand(k, generator=g) * 1.5 + 0.5).to(torch.bfloat16).cuda() if smooth else None
  pd = (torch.randn(k, rank, generator=g) * 0.05).to(torch.bfloat16).cuda() if rank else None
  rc, rs = ref.quantize_nvfp4_ref(x, sm)
  valid = (rs.float() > 0).repeat_interleave(16, dim=1)
  for _ in range(2):  # the second launch checks that the LoRA-down reduction counters were reset
    qa, asc, la = _quantize_impl(x, _rcp_smooth(sm),
                                 pd.T.contiguous() if rank else None, rank, L.rank_pad(rank))
    if L.codes_tiled(k):  # qact is a [M, K/2] view of the tiled codes of ceil(M/128)*128 rows
      qa = L.untile_codes(qa.as_strided((L.ceil_div(m, 128) * 128, k // 2), (k // 2, 1)), m)
    codes = L.unpack_nibbles(qa)
    ks = L.unpack_sf_atoms(asc, m, k // 16)
    assert (ks.view(torch.uint8) != rs.view(torch.uint8)).float().mean().item() == 0.0
    # rcp.approx vs IEEE division only differ at exact rounding boundaries
    assert ((codes != rc) & valid).float().mean().item() < 1e-3
    if m % 128:  # rows past M inside the last 128-row block carry zero scales
      full = L.unpack_sf_atoms(asc, L.ceil_div(m, 128) * 128, k // 16)
      assert bool((full[m:].view(torch.uint8) == 0).all())
    if rank:
      assert ref.error_metrics(la[:, :rank], ref.lora_down_ref(x, pd))["rel_l2"] < 2e-3
      assert bool((la[:, rank:] == 0).all())


_GEMM_CONFIGS = [
  dict(block_N=256, num_stages=4, raster="n", swizzle=2, cta2=True),
  dict(block_N=256,
       num_stages=4,
       raster="m",
       swizzle=4,
       cta2=False,
       cluster=2,
       a_policy="evict_last",
       w_policy=None),
  dict(block_N=128, num_stages=6, raster="n", swizzle=1, cta2=False, cluster=1),
]


@pytest.mark.parametrize("m,n,k,rank", [(4096, 3072, 3072, 32), (1000, 3072, 3072, 128),
                                        (77, 1536, 1152, 16), (300, 640, 704, 48),
                                        (256, 3072, 3072, 0), (384, 384, 512, 32)])
@pytest.mark.parametrize("cfg", _GEMM_CONFIGS)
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
  out = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device="cuda")
  kern = gemm_w4a4_fp4(m, n, k, rp, rank, True, True, **cfg)
  # Keep every operand alive across the launch (raw pointers do not hold references).
  ops = [_codes(ca), L.pack_sf_atoms(sa), _codes(cw), L.pack_sf_atoms(sw)]
  lora = [L.pad_rank(la, rp), L.pad_rank(lu, rp)] if rank else []
  kern(*[t.data_ptr() for t in ops], *([t.data_ptr() for t in lora] if rank else [0, 0]),
       sc.data_ptr(), bias.data_ptr(), out.data_ptr())
  torch.cuda.synchronize()
  y = ref.dequant_nvfp4(ca, sa) @ ref.dequant_nvfp4(cw, sw).T
  if rank:
    y = y + la.float() @ lu.float().T
  y = y * sc[None] + bias.float()[None]
  assert not torch.isnan(out.float()).any()
  assert ref.error_metrics(out, y)["rel_l2"] < 5e-3


def test_nvfp4_gemm_without_scale_and_bias() -> None:
  _require_gpu()
  from cache_dit.kernels._tilelang.svdq_nvfp4 import gemm_w4a4_fp4

  g = torch.Generator().manual_seed(5)
  m, n, k, rank = 520, 768, 1024, 32
  ca, sa = _rand_nvfp4(m, k, g)
  cw, sw = _rand_nvfp4(n, k, g)
  la = (torch.randn(m, rank, generator=g) * 0.5).to(torch.bfloat16).cuda()
  lu = (torch.randn(n, rank, generator=g) * 0.5).to(torch.bfloat16).cuda()
  out = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
  kern = gemm_w4a4_fp4(m, n, k, 64, rank, False, False)
  ops = [
    _codes(ca),
    L.pack_sf_atoms(sa),
    _codes(cw),
    L.pack_sf_atoms(sw),
    L.pad_rank(la, 64),
    L.pad_rank(lu, 64)
  ]
  kern(*[t.data_ptr() for t in ops], 0, 0, out.data_ptr())
  torch.cuda.synchronize()
  y = ref.dequant_nvfp4(ca, sa) @ ref.dequant_nvfp4(cw, sw).T + la.float() @ lu.float().T
  assert ref.error_metrics(out, y)["rel_l2"] < 5e-3


# ----------------------------------------------------------------------------------------------
# GPU: SVDQW4A4Linear(runtime_kernel="tilelang")
# ----------------------------------------------------------------------------------------------
def _quantized_linear(k, n, rank, seed=6):
  from cache_dit.quantization.svdquant import SVDQW4A4Linear, _quantize_svdq_w4a4_layer

  torch.manual_seed(seed)
  lin = nn.Linear(k, n, bias=True).cuda().to(torch.bfloat16)
  sd = _quantize_svdq_w4a4_layer(lin,
                                 torch.randn(128, k, device="cuda", dtype=torch.bfloat16),
                                 rank=rank,
                                 precision="nvfp4",
                                 torch_dtype=torch.bfloat16,
                                 device="cuda",
                                 return_state_dict=True)
  mod = SVDQW4A4Linear(k,
                       n,
                       rank=rank,
                       bias=True,
                       precision="nvfp4",
                       runtime_kernel="tilelang",
                       torch_dtype=torch.bfloat16,
                       device="cuda")
  mod.load_state_dict(sd)
  return lin, mod


def _fp32_reference(x, mod):
  from cache_dit.quantization.svdquant.packing import convert_svdq_nvfp4_pack_to_cute

  n, k = mod._padded_out_features, mod._padded_in_features
  q, ws, up, down, b, wcs, sm = convert_svdq_nvfp4_pack_to_cute(mod.qweight, mod.wscales,
                                                                mod.proj_up, mod.proj_down,
                                                                mod.bias, mod.wcscales,
                                                                mod.smooth_factor)
  w_deq = ref.dequant_nvfp4(L.unpack_nibbles(q), L.unpack_sf_atoms(ws, n, k // 16))
  ac, asf = ref.quantize_nvfp4_ref(x, sm)
  y = ref.svdq_gemm_ref(ref.dequant_nvfp4(ac, asf), w_deq, ref.lora_down_ref(x, down), up, b, wcs,
                        1.0)
  return y[:, :mod.out_features]


@pytest.mark.parametrize("k,n,rank,lead", [(1152, 768, 32, (3, 111)), (704, 640, 48, (300, )),
                                           (1008, 1000, 16, (77, ))])
def test_svdq_linear_tilelang_runtime(k, n, rank, lead) -> None:
  _require_gpu()
  lin, mod = _quantized_linear(k, n, rank)
  assert mod.lora_layout == "row_major"
  x = torch.randn(*lead, k, device="cuda", dtype=torch.bfloat16)
  with torch.no_grad():
    y = mod(x)
    y_bf = lin(x)
    out = torch.empty_like(y)
    y_out = mod(x, output=out)
  assert y.shape == (*lead, n)
  assert torch.equal(y, y_out)
  # The kernels implement the native SVDQ NVFP4 contract: match its fp32 reference closely ...
  x2 = x.reshape(-1, k)
  if mod._needs_k_pad:
    x2 = torch.nn.functional.pad(x2, (0, mod._padded_in_features - k))
  assert ref.error_metrics(y.reshape(-1, n), _fp32_reference(x2, mod))["rel_l2"] < 1e-2
  # ... and the quantization error vs the BF16 layer stays at the level of the format.
  assert ref.error_metrics(y, y_bf)["cosine"] > 0.98


def test_svdq_linear_tilelang_rejects_int4() -> None:
  from cache_dit.quantization.svdquant import SVDQW4A4Linear

  with pytest.raises(ValueError, match="nvfp4"):
    SVDQW4A4Linear(256, 256, rank=32, precision="int4", runtime_kernel="tilelang")


def test_svdq_quantizer_creates_tilelang_runtime() -> None:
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
      quant_type="svdq_nvfp4_r32_dq",
      regional_quantize=False,
      svdq_kwargs={
        "runtime_kernel": "tilelang",
        "lora_layout": "row_major"
      },
    )
    mod = cache_dit.quantize(lin, config)
    y = mod(x)
  assert y.shape == expected.shape
  assert ref.error_metrics(y, expected)["cosine"] > 0.98


def test_tilelang_ops_are_cuda_graph_capturable() -> None:
  _require_gpu()
  from cache_dit.kernels._tilelang import svdq as tl

  _, mod = _quantized_linear(512, 384, 32)
  pack = mod._get_tilelang_pack()
  x = torch.randn(200, 512, device="cuda", dtype=torch.bfloat16)
  with torch.no_grad():
    y_eager = tl.svdq_linear_w4a4_tilelang(x, pack)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
      tl.svdq_linear_w4a4_tilelang(x, pack)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
      y_graph = tl.svdq_linear_w4a4_tilelang(x, pack)
    graph.replay()
    torch.cuda.synchronize()
  assert torch.equal(y_eager, y_graph)
