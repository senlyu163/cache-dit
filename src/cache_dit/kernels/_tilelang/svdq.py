"""Public TileLang SVDQuant W4A4 (NVFP4) operators for SM100-family GPUs (tuned for Jetson Thor).

Usage::

  from cache_dit.kernels._tilelang import svdq as tl_svdq

  pack = tl_svdq.prepare_nvfp4_pack_from_native(module.qweight, module.wscales, module.proj_up,
                                                module.proj_down, module.bias, module.wcscales,
                                                module.smooth_factor, alpha=module.wtscale)
  y = tl_svdq.svdq_linear_w4a4_tilelang(x, pack)          # quantize + fused GEMM

or the two steps separately (``svdq_quantize_w4a4_tilelang`` / ``svdq_gemm_w4a4_tilelang``).
Both are also registered as ``torch.ops.cache_dit_tilelang.*`` custom ops (opaque to
``torch.compile``, CUDA-graph capturable: kernels launch on the current stream).

Weights are converted once at load time (:func:`prepare_nvfp4_pack` / ``*_from_native``): the
NVFP4 weight codes and 128x4 scale atoms of the CuTe pack are used unchanged; the LoRA-up factor is
folded by ``1 / (alpha * wcscales)`` so it shares the GEMM's FP32 TMEM accumulator.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from . import _layouts as L
from ._compile import ptr
from ._tuning import gemm_config, note_gemm_launch, quant_config


@dataclass
class SVDQTileLangPack:
  """Weight-side tensors of one SVDQ W4A4 NVFP4 linear layer in the TileLang layout."""

  n: int
  k: int
  rank: int
  rank_pad: int
  dtype: torch.dtype
  qweight: torch.Tensor  # uint8 [N, K/2]: tiled layout (_layouts.tile_codes) when K % 256 == 0
  wscales: torch.Tensor  # uint8 flat 128x4 scale atoms
  lora_up: torch.Tensor | None  # bf16 [N, rank_pad], folded by 1 / s
  scale: torch.Tensor | None  # fp32 [N] epilogue scale (alpha * wcscales)
  bias: torch.Tensor | None  # bf16 [N]
  lora_down_t: torch.Tensor | None  # bf16 [rank, K] (lora_scales folded)
  rsmooth: torch.Tensor | None  # fp32 [K] = rcp.approx(smooth)

  @property
  def out_features(self) -> int:
    return self.n

  @property
  def in_features(self) -> int:
    return self.k


def _rcp_smooth(smooth: torch.Tensor | None) -> torch.Tensor | None:
  if smooth is None:
    return None
  from .svdq_quant import rcp_smooth

  smooth = smooth.to(torch.bfloat16).contiguous()
  out = torch.empty(smooth.numel(), dtype=torch.float32, device=smooth.device)
  rcp_smooth(smooth.numel())(ptr(smooth), ptr(out))
  return out


def _lora_down_t(proj_down: torch.Tensor | None, lora_scales):
  if proj_down is None or proj_down.shape[1] == 0:
    return None
  pd = proj_down.float()
  if lora_scales is not None:
    scales = torch.as_tensor(list(lora_scales), dtype=torch.float32, device=pd.device)
    pd = pd * scales.repeat_interleave(16)[:pd.shape[1]][None, :]
  return pd.T.contiguous().to(torch.bfloat16)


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
  rank = 0 if proj_up is None else int(proj_up.shape[1])
  if rank % 16 != 0:
    raise ValueError(
      f"TileLang SVDQ kernels need a LoRA rank that is a multiple of 16, got {rank}.")
  lora_up, scale = (None, None)
  if rank:
    lora_up, scale = L.fold_lora_up(proj_up.to(torch.bfloat16), wcscales, alpha)
  elif wcscales is not None or (alpha not in (None, 1.0)):
    s = torch.full((n, ), 1.0 if alpha is None else float(alpha), device=qweight.device)
    if wcscales is not None:
      s = s * wcscales.float()
    scale = s.contiguous()
  return SVDQTileLangPack(
    n=n,
    k=k,
    rank=rank,
    rank_pad=L.rank_pad(rank),
    dtype=torch.bfloat16,
    qweight=(L.tile_codes(qweight.contiguous().view(torch.uint8))
             if L.codes_tiled(k) else qweight.contiguous().view(torch.uint8)),
    wscales=wscales.contiguous().view(torch.uint8),
    lora_up=lora_up,
    scale=scale,
    bias=None if bias is None else bias.to(torch.bfloat16).contiguous(),
    lora_down_t=_lora_down_t(proj_down, lora_scales) if rank else None,
    rsmooth=_rcp_smooth(smooth),
  )


def prepare_nvfp4_pack_from_native(qweight,
                                   wscales,
                                   proj_up,
                                   proj_down,
                                   bias,
                                   wcscales,
                                   smooth,
                                   alpha: float | None = 1.0,
                                   lora_scales=None) -> SVDQTileLangPack:
  """Build the TileLang NVFP4 pack from a native (nunchaku-layout) SVDQ checkpoint pack."""

  from ...quantization.svdquant.packing import convert_svdq_nvfp4_pack_to_cute

  (q, ws, up, down, b, wcs, sm) = convert_svdq_nvfp4_pack_to_cute(qweight, wscales, proj_up,
                                                                  proj_down, bias, wcscales, smooth)
  return prepare_nvfp4_pack(q, ws, up if up.shape[1] else None, down if up.shape[1] else None, b,
                            wcs, sm, alpha, lora_scales)


# ----------------------------------------------------------------------------------------------
# Raw launchers (shapes from tensors; outputs allocated here)
# ----------------------------------------------------------------------------------------------
def alloc_quant_outputs(m: int, k: int, rank_pad: int,
                        device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """Output buffers of :func:`svdq_quantize_w4a4_tilelang` for ``x [m, k]``.

  ``qact`` is an opaque ``uint8 [m, k / 2]`` view: with ``k % 256 == 0`` its storage holds the
  tiled codes of ``ceil(m / 128) * 128`` rows, so it must be passed to the GEMM as is (no copy).
  """

  if L.codes_tiled(k):
    # Tiled codes cover whole 128-row blocks; the returned [M, K / 2] view keeps the GEMM ABI.
    qact = torch.empty(L.ceil_div(m, 128) * 128, k // 2, dtype=torch.uint8, device=device)[:m]
  else:
    qact = torch.empty(m, k // 2, dtype=torch.uint8, device=device)
  ascales = torch.empty(L.sf_atom_bytes(m, k), dtype=torch.uint8, device=device)
  lora_act = torch.empty(m,
                         max(rank_pad, 64) if rank_pad else 0,
                         dtype=torch.bfloat16,
                         device=device)
  return qact, ascales, lora_act


def _quantize_impl(
  x: torch.Tensor,
  rsmooth: torch.Tensor | None,
  lora_down_t: torch.Tensor | None,
  rank: int,
  rank_pad: int,
  out: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  from .svdq_quant import quant_scratch, quantize_w4a4

  m, k = x.shape
  x = x.contiguous()
  dev = x.device
  qact, ascales, lora_act = out if out is not None else alloc_quant_outputs(
    m, k, rank_pad if rank else 0, dev)
  cfg = quant_config(m, k, rank)
  part, cnt = quant_scratch(m, k, rank, cfg.get("workers"), dev) if rank else (None, None)
  kern = quantize_w4a4(m, k, rank, max(rank_pad, 64), rsmooth is not None, **cfg)
  kern(ptr(x), ptr(rsmooth), ptr(lora_down_t), ptr(qact), ptr(ascales), ptr(lora_act), ptr(part),
       ptr(cnt))
  return qact, ascales, lora_act


def _gemm_impl(qact: torch.Tensor, ascales: torch.Tensor, lora_act: torch.Tensor | None,
               qweight: torch.Tensor, wscales: torch.Tensor, lora_up: torch.Tensor | None,
               scale: torch.Tensor | None, bias: torch.Tensor | None, rank: int, rank_pad: int,
               out: torch.Tensor | None) -> torch.Tensor:
  from .svdq_nvfp4 import gemm_w4a4_fp4

  m, k = qact.shape[0], qact.shape[1] * 2
  n = qweight.shape[0]
  if out is None:
    out = torch.empty(m, n, dtype=torch.bfloat16, device=qact.device)
  note_gemm_launch(m, n, k, rank, scale is not None, bias is not None)
  cfg = gemm_config(m, n, k, rank)
  kern = gemm_w4a4_fp4(m, n, k, rank_pad, rank, scale is not None, bias is not None, **cfg)
  kern(ptr(qact), ptr(ascales), ptr(qweight), ptr(wscales),
       ptr(lora_act) if rank else 0,
       ptr(lora_up) if rank else 0, ptr(scale), ptr(bias), ptr(out))
  return out


# ----------------------------------------------------------------------------------------------
# torch.library registration
# ----------------------------------------------------------------------------------------------
_LIB = torch.library.Library("cache_dit_tilelang", "DEF")
_LIB.define("svdq_quantize_w4a4(Tensor x, Tensor? rsmooth, Tensor? lora_down_t, int rank, "
            "int rank_pad) -> (Tensor, Tensor, Tensor)")
_LIB.define("svdq_gemm_w4a4(Tensor qact, Tensor ascales, Tensor? lora_act, Tensor qweight, "
            "Tensor wscales, Tensor? lora_up, Tensor? scale, Tensor? bias, int rank, "
            "int rank_pad) -> Tensor")


@torch.library.impl(_LIB, "svdq_quantize_w4a4", "CUDA")
def _quantize_cuda(x, rsmooth, lora_down_t, rank, rank_pad):
  return _quantize_impl(x, rsmooth, lora_down_t, rank, rank_pad)


@torch.library.impl(_LIB, "svdq_gemm_w4a4", "CUDA")
def _gemm_cuda(qact, ascales, lora_act, qweight, wscales, lora_up, scale, bias, rank, rank_pad):
  return _gemm_impl(qact, ascales, lora_act, qweight, wscales, lora_up, scale, bias, rank, rank_pad,
                    None)


@torch.library.register_fake("cache_dit_tilelang::svdq_quantize_w4a4")
def _quantize_fake(x, rsmooth, lora_down_t, rank, rank_pad):
  m, k = x.shape
  qact = x.new_empty(m, k // 2, dtype=torch.uint8)
  ascales = x.new_empty(L.sf_atom_bytes(m, k), dtype=torch.uint8)
  lora_act = x.new_empty(m, max(rank_pad, 64) if rank else 0, dtype=torch.bfloat16)
  return qact, ascales, lora_act


@torch.library.register_fake("cache_dit_tilelang::svdq_gemm_w4a4")
def _gemm_fake(qact, ascales, lora_act, qweight, wscales, lora_up, scale, bias, rank, rank_pad):
  return qact.new_empty(qact.shape[0], qweight.shape[0], dtype=torch.bfloat16)


# ----------------------------------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------------------------------
def svdq_quantize_w4a4_tilelang(
  x: torch.Tensor,
  pack: SVDQTileLangPack,
  out: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """Quantize activations ``x [M, K]`` for :func:`svdq_gemm_w4a4_tilelang` (one pass over ``x``).

  :param out: Optional buffers from :func:`alloc_quant_outputs` (static buffers, e.g. for CUDA
    graphs); written in place and returned.

  :returns: ``(qact, ascales, lora_act)``: ``qact`` is an opaque ``uint8 [M, K/2]`` view of the
    NVFP4 codes (tiled layout over ``ceil(M / 128) * 128`` rows when ``K % 256 == 0``), ``ascales``
    the flat 128x4 scale atoms, ``lora_act`` the BF16 ``[M, R_pad]`` LoRA-down activations.
  """

  if x.dtype != torch.bfloat16:
    x = x.to(torch.bfloat16)
  if out is not None:
    return _quantize_impl(x, pack.rsmooth, pack.lora_down_t, pack.rank, pack.rank_pad, out)
  return torch.ops.cache_dit_tilelang.svdq_quantize_w4a4(x, pack.rsmooth, pack.lora_down_t,
                                                         pack.rank, pack.rank_pad)


def svdq_gemm_w4a4_tilelang(qact: torch.Tensor,
                            ascales: torch.Tensor,
                            lora_act: torch.Tensor | None,
                            pack: SVDQTileLangPack,
                            out: torch.Tensor | None = None) -> torch.Tensor:
  """Fused W4A4 GEMM + LoRA-up + scale + bias: BF16 ``[M, N]``."""

  if out is not None:
    return _gemm_impl(qact, ascales, lora_act, pack.qweight, pack.wscales, pack.lora_up, pack.scale,
                      pack.bias, pack.rank, pack.rank_pad, out)
  return torch.ops.cache_dit_tilelang.svdq_gemm_w4a4(qact, ascales, lora_act if pack.rank else None,
                                                     pack.qweight, pack.wscales, pack.lora_up,
                                                     pack.scale, pack.bias, pack.rank,
                                                     pack.rank_pad)


def svdq_linear_w4a4_tilelang(x: torch.Tensor, pack: SVDQTileLangPack) -> torch.Tensor:
  """``y = SVDQLinear(x)`` for ``x [..., K]``: activation quantization + fused W4A4 GEMM."""

  lead = x.shape[:-1]
  x2 = x.reshape(-1, x.shape[-1])
  qact, ascales, lora_act = svdq_quantize_w4a4_tilelang(x2, pack)
  y = svdq_gemm_w4a4_tilelang(qact, ascales, lora_act, pack)
  return y.reshape(*lead, pack.n)


__all__ = [
  "SVDQTileLangPack",
  "alloc_quant_outputs",
  "prepare_nvfp4_pack",
  "prepare_nvfp4_pack_from_native",
  "svdq_quantize_w4a4_tilelang",
  "svdq_gemm_w4a4_tilelang",
  "svdq_linear_w4a4_tilelang",
]
