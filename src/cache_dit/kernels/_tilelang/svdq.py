"""Public TileLang SVDQuant W4A4 operators (NVFP4 / INT4) for SM100-family GPUs (Jetson Thor).

Usage::

  from cache_dit.kernels._tilelang import svdq as tl_svdq

  pack = tl_svdq.prepare_nvfp4_pack_from_native(module.qweight, module.wscales, module.proj_up,
                                                module.proj_down, module.bias, module.wcscales,
                                                module.smooth_factor, alpha=module.wtscale)
  y = tl_svdq.svdq_linear_w4a4_tilelang(x, pack)          # quantize + fused GEMM

or the two steps separately (``svdq_quantize_w4a4_tilelang`` / ``svdq_gemm_w4a4_tilelang``).
Both are also registered as ``torch.ops.cache_dit_tilelang.*`` custom ops (opaque to
``torch.compile``, CUDA-graph capturable: kernels launch on the current stream).

Weights are converted once at load time (:func:`prepare_nvfp4_pack` / ``*_from_native``):
the NVFP4 weight codes and 128x4 scale atoms of the CuTe pack are used unchanged; the LoRA-up
factor is folded by ``1 / (alpha * wcscales)`` so it shares the GEMM's FP32 TMEM accumulator.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from . import _layouts as L
from ._compile import ptr
from ._tuning import gemm_config, quant_config


@dataclass
class SVDQTileLangPack:
  """Weight-side tensors of one SVDQ W4A4 linear layer in the TileLang layout."""

  fp4: bool
  n: int
  k: int
  rank: int
  rank_pad: int
  dtype: torch.dtype
  act_unsigned: bool
  qweight: torch.Tensor  # uint8 [N, K/2]
  wscales: torch.Tensor  # fp4: flat 128x4 atoms; int4: [K/64, N] in dtype
  lora_up: torch.Tensor | None  # [N, rank_pad] (fp4: folded by 1 / s)
  scale: torch.Tensor | None  # fp32 [N] epilogue scale (fp4: alpha * wcscales)
  bias: torch.Tensor | None  # [N] in dtype
  lora_down_t: torch.Tensor | None  # [rank, K] in dtype (lora_scales folded)
  rsmooth: torch.Tensor | None  # fp32 [K] = rcp.approx(smooth)

  @property
  def out_features(self) -> int:
    return self.n

  @property
  def in_features(self) -> int:
    return self.k


def _rcp_smooth(smooth: torch.Tensor | None, dtype: torch.dtype) -> torch.Tensor | None:
  if smooth is None:
    return None
  from .svdq_quant import rcp_smooth

  smooth = smooth.to(dtype).contiguous()
  out = torch.empty(smooth.numel(), dtype=torch.float32, device=smooth.device)
  rcp_smooth(smooth.numel(), "bfloat16" if dtype == torch.bfloat16 else "float16")(
    ptr(smooth), ptr(out))
  return out


def _lora_down_t(proj_down: torch.Tensor | None, lora_scales, dtype: torch.dtype):
  if proj_down is None or proj_down.shape[1] == 0:
    return None
  pd = proj_down.float()
  if lora_scales is not None:
    scales = torch.as_tensor(list(lora_scales), dtype=torch.float32, device=pd.device)
    pd = pd * scales.repeat_interleave(16)[:pd.shape[1]][None, :]
  return pd.T.contiguous().to(dtype)


def prepare_nvfp4_pack(qweight: torch.Tensor,
                       wscales: torch.Tensor,
                       proj_up: torch.Tensor | None,
                       proj_down: torch.Tensor | None,
                       bias: torch.Tensor | None,
                       wcscales: torch.Tensor | None,
                       smooth: torch.Tensor | None,
                       alpha: float | None = 1.0,
                       lora_scales=None) -> SVDQTileLangPack:
  """Build the TileLang NVFP4 pack from the CuTe (row-major) weight-side tensors.

  :param qweight: Row-major E2M1 codes ``[N, K / 2]`` (int8/uint8).
  :param wscales: Flat CUTLASS 128x4 atom FP8 scales of ``qweight``.
  :param proj_up: Row-major LoRA-up ``[N, R]`` (or ``None`` / rank 0).
  :param proj_down: Row-major LoRA-down ``[K, R]`` (already divided by the smoothing factor).
  :param bias: Optional ``[N]`` bias.
  :param wcscales: Optional per-channel ``[N]`` weight scales.
  :param smooth: Optional ``[K]`` smoothing vector (activations are divided by it).
  :param alpha: Global weight-tensor scale (``wtscale``; 1.0 in cache-dit checkpoints).
  :param lora_scales: Optional per-16-rank LoRA scales, folded into ``proj_down``.
  """

  n, k2 = qweight.shape
  k = k2 * 2
  dtype = torch.bfloat16
  rank = 0 if proj_up is None else int(proj_up.shape[1])
  lora_up, scale = (None, None)
  if rank:
    lora_up, scale = L.fold_lora_up(proj_up.to(dtype), wcscales, alpha)
  elif wcscales is not None or (alpha not in (None, 1.0)):
    s = torch.full((n,), 1.0 if alpha is None else float(alpha), device=qweight.device)
    if wcscales is not None:
      s = s * wcscales.float()
    scale = s.contiguous()
  return SVDQTileLangPack(
    fp4=True,
    n=n,
    k=k,
    rank=rank,
    rank_pad=L.rank_pad(rank),
    dtype=dtype,
    act_unsigned=False,
    qweight=qweight.contiguous().view(torch.uint8),
    wscales=wscales.contiguous().view(torch.uint8),
    lora_up=lora_up,
    scale=scale,
    bias=None if bias is None else bias.to(dtype).contiguous(),
    lora_down_t=_lora_down_t(proj_down, lora_scales, dtype) if rank else None,
    rsmooth=_rcp_smooth(smooth, dtype),
  )


def prepare_nvfp4_pack_from_native(qweight, wscales, proj_up, proj_down, bias, wcscales, smooth,
                                   alpha: float | None = 1.0,
                                   lora_scales=None) -> SVDQTileLangPack:
  """Build the TileLang NVFP4 pack from a native (nunchaku-layout) SVDQ checkpoint pack."""

  from ...quantization.svdquant.packing import convert_svdq_nvfp4_pack_to_cute

  (q, ws, up, down, b, wcs, sm) = convert_svdq_nvfp4_pack_to_cute(qweight, wscales, proj_up,
                                                                   proj_down, bias, wcscales,
                                                                   smooth)
  return prepare_nvfp4_pack(q, ws, up if up.shape[1] else None, down if up.shape[1] else None, b,
                            wcs, sm, alpha, lora_scales)


def prepare_int4_pack_from_native(qweight,
                                  wscales,
                                  proj_up,
                                  proj_down,
                                  bias,
                                  smooth,
                                  *,
                                  act_unsigned: bool = False,
                                  lora_scales=None) -> SVDQTileLangPack:
  """Build the TileLang INT4 pack from a native INT4 SVDQ checkpoint pack (one-time)."""

  d = L.convert_svdq_int4_pack_to_tilelang(qweight, wscales, proj_up, proj_down, bias, smooth)
  dtype = d["wscales"].dtype
  n, k2 = d["qweight"].shape
  rank = int(d["proj_up"].shape[1])
  return SVDQTileLangPack(
    fp4=False,
    n=n,
    k=k2 * 2,
    rank=rank,
    rank_pad=L.rank_pad(rank),
    dtype=dtype,
    act_unsigned=act_unsigned,
    qweight=d["qweight"],
    wscales=d["wscales"],
    lora_up=L.pad_rank(d["proj_up"].to(dtype), L.rank_pad(rank)) if rank else None,
    scale=None,
    bias=None if d["bias"] is None else d["bias"].to(dtype).contiguous(),
    lora_down_t=_lora_down_t(d["proj_down"], lora_scales, dtype) if rank else None,
    rsmooth=_rcp_smooth(d["smooth"], dtype),
  )


# ----------------------------------------------------------------------------------------------
# Raw launchers (shapes from tensors; outputs allocated here)
# ----------------------------------------------------------------------------------------------
def _dtype_name(dtype: torch.dtype) -> str:
  return {torch.bfloat16: "bfloat16", torch.float16: "float16"}[dtype]


def _quantize_impl(x: torch.Tensor, rsmooth: torch.Tensor | None, lora_down_t: torch.Tensor | None,
                   rank: int, rank_pad: int, fp4: bool,
                   act_unsigned: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  from .svdq_quant import quantize_w4a4

  m, k = x.shape
  x = x.contiguous()
  dev = x.device
  qact = torch.empty(m, k // 2, dtype=torch.uint8, device=dev)
  if fp4:
    ascales = torch.empty(L.sf_atom_bytes(m, k), dtype=torch.uint8, device=dev)
  else:
    ascales = torch.empty(k // 64, L.ceil_div(m, 128) * 128, dtype=x.dtype, device=dev)
  lora_act = torch.empty(m, max(rank_pad, 64) if rank else 0, dtype=x.dtype, device=dev)
  cfg = quant_config(m, k, rank, fp4)
  kern = quantize_w4a4(m, k, rank, max(rank_pad, 64), fp4, _dtype_name(x.dtype), rsmooth is not None,
                       act_unsigned, cfg["num_stages"], cfg["sub_tiles"], cfg["x_evict_first"],
                       cfg["staged_store"])
  kern(ptr(x), ptr(rsmooth), ptr(lora_down_t), ptr(qact), ptr(ascales), ptr(lora_act))
  return qact, ascales, lora_act


def _gemm_impl(qact: torch.Tensor, ascales: torch.Tensor, lora_act: torch.Tensor | None,
               qweight: torch.Tensor, wscales: torch.Tensor, lora_up: torch.Tensor | None,
               scale: torch.Tensor | None, bias: torch.Tensor | None, rank: int, rank_pad: int,
               fp4: bool, out: torch.Tensor | None) -> torch.Tensor:
  m, k = qact.shape[0], qact.shape[1] * 2
  n = qweight.shape[0]
  if fp4:
    out_dtype = torch.bfloat16
  else:
    out_dtype = wscales.dtype
  if out is None:
    out = torch.empty(m, n, dtype=out_dtype, device=qact.device)
  cfg = gemm_config(m, n, k, rank, fp4)
  if fp4:
    from .svdq_nvfp4 import gemm_w4a4_fp4

    kern = gemm_w4a4_fp4(m, n, k, rank_pad, rank, scale is not None, bias is not None, **cfg)
    kern(ptr(qact), ptr(ascales), ptr(qweight), ptr(wscales), ptr(lora_act) if rank else 0,
         ptr(lora_up) if rank else 0, ptr(scale), ptr(bias), ptr(out))
  else:
    from .svdq_int4 import gemm_w4a4_int4

    kern = gemm_w4a4_int4(m, n, k, rank_pad, rank, bias is not None, _dtype_name(out_dtype), **cfg)
    kern(ptr(qact), ptr(ascales), ptr(qweight), ptr(wscales), ptr(lora_act) if rank else 0,
         ptr(lora_up) if rank else 0, ptr(bias), ptr(out))
  return out


# ----------------------------------------------------------------------------------------------
# torch.library registration
# ----------------------------------------------------------------------------------------------
_LIB = torch.library.Library("cache_dit_tilelang", "DEF")
_LIB.define("svdq_quantize_w4a4(Tensor x, Tensor? rsmooth, Tensor? lora_down_t, int rank, "
            "int rank_pad, bool fp4, bool act_unsigned) -> (Tensor, Tensor, Tensor)")
_LIB.define("svdq_gemm_w4a4(Tensor qact, Tensor ascales, Tensor? lora_act, Tensor qweight, "
            "Tensor wscales, Tensor? lora_up, Tensor? scale, Tensor? bias, int rank, int rank_pad, "
            "bool fp4) -> Tensor")


@torch.library.impl(_LIB, "svdq_quantize_w4a4", "CUDA")
def _quantize_cuda(x, rsmooth, lora_down_t, rank, rank_pad, fp4, act_unsigned):
  return _quantize_impl(x, rsmooth, lora_down_t, rank, rank_pad, fp4, act_unsigned)


@torch.library.impl(_LIB, "svdq_gemm_w4a4", "CUDA")
def _gemm_cuda(qact, ascales, lora_act, qweight, wscales, lora_up, scale, bias, rank, rank_pad,
               fp4):
  return _gemm_impl(qact, ascales, lora_act, qweight, wscales, lora_up, scale, bias, rank,
                    rank_pad, fp4, None)


@torch.library.register_fake("cache_dit_tilelang::svdq_quantize_w4a4")
def _quantize_fake(x, rsmooth, lora_down_t, rank, rank_pad, fp4, act_unsigned):
  m, k = x.shape
  qact = x.new_empty(m, k // 2, dtype=torch.uint8)
  if fp4:
    ascales = x.new_empty(L.sf_atom_bytes(m, k), dtype=torch.uint8)
  else:
    ascales = x.new_empty(k // 64, L.ceil_div(m, 128) * 128)
  lora_act = x.new_empty(m, max(rank_pad, 64) if rank else 0)
  return qact, ascales, lora_act


@torch.library.register_fake("cache_dit_tilelang::svdq_gemm_w4a4")
def _gemm_fake(qact, ascales, lora_act, qweight, wscales, lora_up, scale, bias, rank, rank_pad,
               fp4):
  dtype = torch.bfloat16 if fp4 else wscales.dtype
  return qact.new_empty(qact.shape[0], qweight.shape[0], dtype=dtype)


# ----------------------------------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------------------------------
def svdq_quantize_w4a4_tilelang(
    x: torch.Tensor, pack: SVDQTileLangPack) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """Quantize activations ``x [M, K]`` for :func:`svdq_gemm_w4a4_tilelang` (one pass over ``x``).

  :returns: ``(qact uint8 [M, K/2], ascales, lora_act [M, R_pad])`` -- NVFP4 ``ascales`` are the
    flat 128x4 atoms, INT4 ``ascales`` are ``[K/64, ceil(M/128)*128]`` in the model dtype.
  """

  if x.dtype != pack.dtype:
    x = x.to(pack.dtype)
  return torch.ops.cache_dit_tilelang.svdq_quantize_w4a4(x, pack.rsmooth, pack.lora_down_t,
                                                         pack.rank, pack.rank_pad, pack.fp4,
                                                         pack.act_unsigned)


def svdq_gemm_w4a4_tilelang(qact: torch.Tensor,
                            ascales: torch.Tensor,
                            lora_act: torch.Tensor | None,
                            pack: SVDQTileLangPack,
                            out: torch.Tensor | None = None) -> torch.Tensor:
  """Fused W4A4 GEMM + LoRA-up + scale + bias: ``[M, N]`` in the model dtype."""

  if out is not None:
    return _gemm_impl(qact, ascales, lora_act, pack.qweight, pack.wscales, pack.lora_up, pack.scale,
                      pack.bias, pack.rank, pack.rank_pad, pack.fp4, out)
  return torch.ops.cache_dit_tilelang.svdq_gemm_w4a4(qact, ascales,
                                                     lora_act if pack.rank else None,
                                                     pack.qweight, pack.wscales, pack.lora_up,
                                                     pack.scale, pack.bias, pack.rank,
                                                     pack.rank_pad, pack.fp4)


def svdq_linear_w4a4_tilelang(x: torch.Tensor, pack: SVDQTileLangPack) -> torch.Tensor:
  """``y = SVDQLinear(x)`` for ``x [..., K]``: activation quantization + fused W4A4 GEMM."""

  lead = x.shape[:-1]
  x2 = x.reshape(-1, x.shape[-1])
  qact, ascales, lora_act = svdq_quantize_w4a4_tilelang(x2, pack)
  y = svdq_gemm_w4a4_tilelang(qact, ascales, lora_act, pack)
  return y.reshape(*lead, pack.n)


__all__ = [
  "SVDQTileLangPack",
  "prepare_nvfp4_pack",
  "prepare_nvfp4_pack_from_native",
  "prepare_int4_pack_from_native",
  "svdq_quantize_w4a4_tilelang",
  "svdq_gemm_w4a4_tilelang",
  "svdq_linear_w4a4_tilelang",
]
