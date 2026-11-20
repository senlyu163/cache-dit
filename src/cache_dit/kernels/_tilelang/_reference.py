"""Pure-PyTorch reference of the SVDQuant W4A4 math (NVFP4 / INT4) used by tests and benchmarks.

The quantizers reproduce the native/CuTe producers (``csrc/kernels/svdq/cute/fp4/quantize_w4a4.cu``,
``native/core/gemm_w4a4.cuh``) in IEEE fp32; the kernels use the same formulas with
``__fdividef`` / ``rcp.approx`` / fast-math scaling, so a few elements may differ by one code at
exact rounding boundaries (tests bound the mismatch fraction instead of requiring equality).
"""

from __future__ import annotations

import torch

from . import _layouts as L


def smooth_activation(x: torch.Tensor, smooth: torch.Tensor | None) -> torch.Tensor:
  """``dtype(x / smooth)`` in fp32, rounded back to the activation dtype (returned as fp32)."""

  if smooth is None:
    return x.float()
  return (x.float() / smooth.float()[None, :]).to(x.dtype).float()


def quantize_nvfp4_ref(x: torch.Tensor,
                       smooth: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
  """NVFP4 activation quantization of the producers.

  :returns: ``(codes uint8 [M, K] nibbles, scales float8_e4m3fn [M, K / 16])``.
  """

  xs = smooth_activation(x, smooth)
  m, k = xs.shape
  blocks = xs.view(m, k // 16, 16)
  amax = blocks.abs().amax(-1)
  scale = torch.clamp(amax / 6.0, max=448.0)
  rscale = 1.0 / scale  # inf where amax == 0 (codes are then don't-care: their scale is 0)
  q = blocks * rscale[..., None]
  codes = L.e2m1_encode_rn(q).view(m, k)
  return codes, scale.to(torch.float8_e4m3fn)


def quantize_int4_ref(x: torch.Tensor,
                      smooth: torch.Tensor | None,
                      act_unsigned: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
  """INT4 activation quantization of the producers (per 64-element group).

  :returns: ``(codes int8 [M, K] in [-8, 7] (or [0, 15]), scales [M, K / 64] in x.dtype)``.
  """

  xs = smooth_activation(x, smooth)
  m, k = xs.shape
  groups = xs.view(m, k // 64, 64)
  amax = groups.abs().amax(-1)
  scale = amax * (1.0 / (15.0 if act_unsigned else 7.0))
  q = torch.round(groups / scale[..., None]).nan_to_num(0.0)  # round half to even (cvt.rni)
  lo, hi = (0, 15) if act_unsigned else (-8, 7)
  codes = q.clamp(lo, hi).to(torch.int8).view(m, k)
  return codes, scale.to(x.dtype)


def lora_down_ref(x: torch.Tensor, proj_down: torch.Tensor | None) -> torch.Tensor | None:
  """``D = x @ proj_down`` with fp32 accumulation, rounded to the activation dtype."""

  if proj_down is None or proj_down.shape[1] == 0:
    return None
  return (x.float() @ proj_down.float()).to(x.dtype)


def dequant_nvfp4(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
  """``E2M1(codes) * E4M3(scales)`` as fp32 ``[rows, K]``."""

  rows, k = codes.shape
  v = L.e2m1_decode(codes).view(rows, k // 16, 16)
  return (v * scales.float()[..., None]).view(rows, k)


def dequant_int4(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
  """``codes * scales`` (64-element groups) as fp32 ``[rows, K]``; ``scales`` is ``[rows, K/64]``."""

  rows, k = codes.shape
  return (codes.float().view(rows, k // 64, 64) * scales.float()[..., None]).view(rows, k)


def svdq_gemm_ref(a_deq: torch.Tensor,
                  w_deq: torch.Tensor,
                  lora_act: torch.Tensor | None,
                  lora_up: torch.Tensor | None,
                  bias: torch.Tensor | None,
                  wcscales: torch.Tensor | None = None,
                  alpha: float = 1.0) -> torch.Tensor:
  """``alpha * P * wcscales + bias + lora_act @ lora_up^T`` in fp32 (``P = a_deq @ w_deq^T``)."""

  out = a_deq @ w_deq.T
  if alpha != 1.0:
    out = out * alpha
  if wcscales is not None:
    out = out * wcscales.float()[None, :]
  if lora_act is not None and lora_up is not None:
    out = out + lora_act.float() @ lora_up.float().T
  if bias is not None:
    out = out + bias.float()[None, :]
  return out


def error_metrics(out: torch.Tensor, ref: torch.Tensor) -> dict[str, float]:
  """rel_l2, max_abs, mean_abs and cosine similarity of ``out`` against ``ref``."""

  o, r = out.float().flatten(), ref.float().flatten()
  diff = o - r
  return {
    "rel_l2": (diff.norm() / r.norm().clamp_min(1e-30)).item(),
    "max_abs": diff.abs().max().item(),
    "mean_abs": diff.abs().mean().item(),
    "cosine": torch.nn.functional.cosine_similarity(o, r, dim=0).item(),
  }
