"""TileLang CuTeDSL backend vs CUDA backend on the SVDQ W4A4 NVFP4 kernels: bit-exact outputs.

Both backends compile the same TileLang programs; the CuTeDSL build uses the helpers of
``cache_dit.kernels._tilelang._cutedsl``. Skipped unless TileLang's CuTeDSL backend is usable
(``nvidia-cutlass-dsl >= 4.7``) on an SM100-family GPU. Run from the repository root, e.g. with an
isolated cutlass-dsl install (see bench/kernels/tilelang/bench_tilelang_backends.py)::

  PYTHONPATH=.tmp/cutedsl48/nvidia_cutlass_dsl/dsl_packages:.tmp/cutedsl48:src \\
      python -m pytest -q tests/kernels/test_svdquant_tilelang_cutedsl.py
"""

from __future__ import annotations

import pytest
import torch

from cache_dit.kernels._tilelang import _layouts as L
from cache_dit.kernels._tilelang import is_tilelang_available


def _require_cutedsl():
  if not is_tilelang_available():
    pytest.skip("TileLang SVDQ kernels need tilelang and an SM100-family (tcgen05) GPU.")
  try:
    from tilelang.jit.adapter.cutedsl.checks import check_cutedsl_available

    check_cutedsl_available()
  except (ImportError, AssertionError) as err:
    pytest.skip(f"TileLang CuTeDSL backend unavailable: {err}")


def _dummy(dtype):
  return torch.zeros(64, dtype=dtype, device="cuda")


@pytest.mark.parametrize("m,k,rank,smooth", [(4096, 3072, 32, True), (300, 1152, 16, True),
                                             (77, 704, 0, False), (1000, 3072, 128, True),
                                             (256, 192, 48, True)])
def test_quantize_cutedsl_matches_cuda(m, k, rank, smooth) -> None:
  _require_cutedsl()
  from cache_dit.kernels._tilelang._compile import num_sms, ptr
  from cache_dit.kernels._tilelang._cutedsl import compile_prim_cutedsl
  from cache_dit.kernels._tilelang._tuning import quant_config
  from cache_dit.kernels._tilelang.svdq import _rcp_smooth
  from cache_dit.kernels._tilelang.svdq_quant import (make_quantize_w4a4, quant_scratch,
                                                      quantize_w4a4, unit_partition)

  g = torch.Generator().manual_seed(3)
  rd = max(L.rank_pad(rank), 64) if rank else 64
  x = (torch.randn(m, k, generator=g) * 2).to(torch.bfloat16).cuda()
  rs = _rcp_smooth(
    (torch.rand(k, generator=g) * 1.5 + 0.5).to(torch.bfloat16).cuda()) if smooth else None
  pdt = (torch.randn(rank, k, generator=g) * 0.05).to(torch.bfloat16).cuda() if rank else None
  cfg = quant_config(m, k, rank)
  _, _, maxc = unit_partition(m, k, num_sms())
  kc = quantize_w4a4(m, k, rank, rd, smooth, **cfg)
  kd = compile_prim_cutedsl(make_quantize_w4a4(m, k, rank, rd, smooth=smooth, maxc=maxc, **cfg),
                            "q")
  outs = []
  for backend in ("cuda", "cutedsl"):
    qa = torch.zeros(L.ceil_div(m, 128) * 128, k // 2, dtype=torch.uint8, device="cuda")
    asc = torch.zeros(L.sf_atom_bytes(m, k), dtype=torch.uint8, device="cuda")
    la = torch.zeros(m, rd, dtype=torch.bfloat16, device="cuda")
    part, cnt = quant_scratch(m, k, rank, None, "cuda")
    if backend == "cutedsl":
      part, cnt = torch.empty_like(part), torch.zeros_like(cnt)
    for _ in range(2):  # the second launch checks that the reduction counters were reset
      if backend == "cuda":
        kc(ptr(x), ptr(rs), ptr(pdt), ptr(qa), ptr(asc), ptr(la), ptr(part), ptr(cnt))
      else:
        kd(x, rs if smooth else _dummy(torch.float32), pdt if rank else _dummy(torch.bfloat16), qa,
           asc.view(torch.uint32), la, part, cnt)
    torch.cuda.synchronize()
    outs.append((qa, asc, la))
  for a, b in zip(*outs):
    assert torch.equal(a, b)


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


@pytest.mark.parametrize("m,n,k,rank", [(1000, 3072, 3072, 128), (77, 1536, 1152, 16),
                                        (300, 640, 704, 48), (256, 3072, 3072, 0),
                                        (384, 384, 512, 32)])
@pytest.mark.parametrize("cfg", _GEMM_CONFIGS)
def test_nvfp4_gemm_cutedsl_matches_cuda(m, n, k, rank, cfg) -> None:
  _require_cutedsl()
  from cache_dit.kernels._tilelang._compile import ptr
  from cache_dit.kernels._tilelang._cutedsl import compile_prim_cutedsl
  from cache_dit.kernels._tilelang.svdq_nvfp4 import gemm_w4a4_fp4, make_gemm_w4a4_fp4

  g = torch.Generator().manual_seed(4)
  rp = L.rank_pad(rank)
  tile = L.tile_codes if L.codes_tiled(k) else (lambda c: c)
  a = tile(torch.randint(0, 256, (m, k // 2), generator=g, dtype=torch.uint8)).cuda()
  w = tile(torch.randint(0, 256, (n, k // 2), generator=g, dtype=torch.uint8)).cuda()
  asf = L.pack_sf_atoms(
    (torch.rand(m, k // 16, generator=g) * 2 + 0.25).to(torch.float8_e4m3fn)).cuda()
  wsf = L.pack_sf_atoms(
    (torch.rand(n, k // 16, generator=g) * 2 + 0.25).to(torch.float8_e4m3fn)).cuda()
  la = L.pad_rank(
    (torch.randn(m, rank, generator=g) * 0.5).to(torch.bfloat16), rp).cuda() if rank else None
  lu = L.pad_rank(
    (torch.randn(n, rank, generator=g) * 0.5).to(torch.bfloat16), rp).cuda() if rank else None
  sc = (torch.rand(n, generator=g) + 0.5).cuda()
  bias = torch.randn(n, generator=g).to(torch.bfloat16).cuda()
  kc = gemm_w4a4_fp4(m, n, k, rp, rank, True, True, **cfg)
  kd = compile_prim_cutedsl(
    make_gemm_w4a4_fp4(m, n, k, rp, rank=rank, has_scale=True, has_bias=True, **cfg), "g")
  out_c = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device="cuda")
  out_d = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device="cuda")
  kc(ptr(a), ptr(asf), ptr(w), ptr(wsf), ptr(la), ptr(lu), ptr(sc), ptr(bias), ptr(out_c))
  kd(a, asf.view(torch.uint32), w, wsf.view(torch.uint32), la if rank else _dummy(torch.bfloat16),
     lu if rank else _dummy(torch.bfloat16), sc, bias, out_d)
  torch.cuda.synchronize()
  assert not bool(out_c.isnan().any())
  assert torch.equal(out_c, out_d)
