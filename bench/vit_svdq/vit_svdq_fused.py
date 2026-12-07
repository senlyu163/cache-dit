"""Fused batch-1 runtime of a SVDQuant-quantized timm ViT on the TileLang NVFP4 kernels.

``apply_fused_runtime(model)`` rewires a timm ``VisionTransformer`` whose attention / MLP linears are
``SVDQW4A4Linear`` (``runtime_kernel="tilelang"``) so that every activation quantization is fused
into the kernel that produces the activation (report section 5.7, item 1):

====================  ================================================================  =========
linear                producer kernel (``svdq_rowquant``)                               replaces
====================  ================================================================  =========
``attn.qkv``          residual add (previous block's MLP branch) + LayerNorm 1 + quant  add, LN, quant
``attn.proj``         quant of the attention output                                     quant
``mlp.fc1``           residual add (attention branch) + LayerNorm 2 + quant             add, LN, quant
``mlp.fc2``           GELU + quant                                                      GELU, quant
====================  ================================================================  =========

The W4A4 GEMMs are the unchanged TileLang kernels (tuned configs from ``CACHE_DIT_TL_SVDQ_CONFIGS``),
attention stays ``F.scaled_dot_product_attention``. A block is 4 producer + 4 GEMM + 1 attention
launches instead of 14. The producers reproduce the unfused math: residual adds, LayerNorm and GELU
are rounded to BF16 like the PyTorch ops, quantization is bit-identical to the TileLang quantizer.

All intermediate buffers are allocated once per token count and every launch goes through
``TLKernel.launcher()`` (raw pointers, no per-call validation), so eager execution has little host
overhead and the whole forward is CUDA-graph capturable.

``patch_embed_as_gemm(model)`` replaces the 16x16 / stride-16 patch-embedding convolution (cuDNN
picks ``im2col + explicit_convolve_sgemm`` for BF16 on Thor, ~160 us) by a reshape + GEMM (~15 us).
It does not touch quantized layers and is applied to the BF16 baseline as well when comparing.
"""

from __future__ import annotations

import types

import torch
import torch.nn as nn
import torch.nn.functional as F

from cache_dit.kernels._tilelang import _layouts as L
from cache_dit.kernels._tilelang._tuning import gemm_config
from cache_dit.kernels._tilelang.svdq import alloc_quant_outputs
from cache_dit.kernels._tilelang.svdq_nvfp4 import gemm_w4a4_fp4
from cache_dit.kernels._tilelang.svdq_rowquant import gelu_table, rowquant_w4a4
from cache_dit.kernels._tilelang.svdq_rowquant import supports as rowquant_supports


def _p(t: torch.Tensor | None) -> int:
  return 0 if t is None else t.data_ptr()


def _is_svdq(mod: nn.Module) -> bool:
  return type(mod).__name__ == "SVDQW4A4Linear"


# ------------------------------------------------------------------------------------------------
# Patch embedding as a GEMM
# ------------------------------------------------------------------------------------------------
def _patch_embed_forward(self, x: torch.Tensor) -> torch.Tensor:
  b, c, h, w = x.shape
  p = self._gemm_patch
  gh, gw = h // p, w // p
  cols = x.reshape(b, c, gh, p, gw, p).permute(0, 2, 4, 1, 3, 5).reshape(b * gh * gw, c * p * p)
  out = torch.addmm(self._gemm_bias, cols, self._gemm_weight_t).view(b, gh * gw, -1)
  return self.norm(out)


def patch_embed_as_gemm(model: nn.Module) -> nn.Module:
  """Run timm's ``PatchEmbed`` (kernel = stride = patch, flattened NLC output) as one GEMM."""

  pe = model.patch_embed
  conv = pe.proj
  assert isinstance(conv, nn.Conv2d) and conv.kernel_size == conv.stride and conv.padding == (0, 0)
  assert pe.flatten and not getattr(pe, "dynamic_img_pad", False), "flattened NLC output only"
  p = conv.kernel_size[0]
  pe._gemm_patch = p
  pe._gemm_weight_t = conv.weight.detach().reshape(conv.out_channels, -1).t().contiguous()
  bias = conv.bias if conv.bias is not None else torch.zeros(conv.out_channels, device=conv.weight.device)
  pe._gemm_bias = bias.detach().to(conv.weight.dtype).contiguous()
  pe.forward = types.MethodType(_patch_embed_forward, pe)
  return model


# ------------------------------------------------------------------------------------------------
# Fused SVDQ blocks
# ------------------------------------------------------------------------------------------------
class _Linear:
  """Weight-side pointers of one SVDQ layer plus its GEMM launcher for a given M."""

  def __init__(self, mod: nn.Module, m: int):
    assert _is_svdq(mod) and mod.runtime_kernel == "tilelang", type(mod)
    assert not mod._needs_k_pad and not mod._needs_n_strip, "ViT widths are multiples of 128"
    p = mod._get_tilelang_pack()
    self.pack = p
    self.n, self.k, self.rank, self.rank_pad = p.n, p.k, p.rank, p.rank_pad
    cfg = gemm_config(m, p.n, p.k, p.rank)
    tlk = gemm_w4a4_fp4(m, p.n, p.k, p.rank_pad, p.rank, p.scale is not None, p.bias is not None,
                        **cfg)
    self.launch = tlk.launcher()
    self.w_args = (_p(p.qweight), _p(p.wscales))
    self.e_args = (_p(p.scale), _p(p.bias))
    self.lora_up = _p(p.lora_up) if p.rank else 0

  def gemm(self, q, s, d, out) -> None:
    self.launch(q, s, *self.w_args, d if self.rank else 0, self.lora_up, *self.e_args, out)


class _Plan:
  """Buffers, kernels and launch arguments of the fused blocks for one token count M."""

  def __init__(self, fused: "FusedSVDQBlocks", m: int, device):
    self.m = m
    c, hid = fused.dim, fused.hidden
    bf16 = torch.bfloat16
    self.h = torch.empty(m, c, dtype=bf16, device=device)  # residual stream (updated in place)
    self.qkv = torch.empty(m, 3 * c, dtype=bf16, device=device)
    self.proj = torch.empty(m, c, dtype=bf16, device=device)
    self.fc1 = torch.empty(m, hid, dtype=bf16, device=device)
    self.fc2 = torch.empty(m, c, dtype=bf16, device=device)
    self.layers = []
    rp = max(L.rank_pad(fused.rank), 64)
    self.q_c = alloc_quant_outputs(m, c, rp, device)  # K = dim: qkv / proj / fc1 inputs
    self.q_h = alloc_quant_outputs(m, hid, rp, device)  # K = hidden: fc2 input
    for blk in fused.blocks:
      lin = {name: _Linear(mod, m) for name, mod in (("qkv", blk.attn.qkv), ("proj", blk.attn.proj),
                                                      ("fc1", blk.mlp.fc1), ("fc2", blk.mlp.fc2))}
      for name, kk in (("qkv", c), ("proj", c), ("fc1", c), ("fc2", hid)):
        assert lin[name].k == kk and lin[name].rank == fused.rank, (name, lin[name].k, lin[name].rank)
      self.layers.append(lin)
    r, rpad = fused.rank, L.rank_pad(fused.rank)

    def producer(k, mode, resid, eps=1e-6):
      return rowquant_w4a4(m, k, r, max(rpad, 64), mode, resid, True, float(eps)).launcher()

    eps1 = {float(b.norm1.eps) for b in fused.blocks} | {float(b.norm2.eps) for b in fused.blocks}
    assert len(eps1) == 1, eps1
    self.eps = eps1.pop()
    self.k_ln = producer(c, "layernorm", False, self.eps)  # block 0, LayerNorm 1
    self.k_ln_res = producer(c, "layernorm", True, self.eps)
    self.k_plain = producer(c, "none", False)
    self.k_gelu = producer(hid, "gelu", False)
    self.gelu_tab = gelu_table(device)  # BF16 GELU table of the fused GELU producer
    self.p_gelu_tab = _p(self.gelu_tab)


class FusedSVDQBlocks(nn.Module):
  """Drop-in replacement of ``model.blocks`` (an ``nn.Sequential`` of timm ``Block``)."""

  def __init__(self, blocks: nn.Sequential):
    super().__init__()
    self.blocks = blocks  # keeps the parameters (and the SVDQ packs) registered
    b0 = blocks[0]
    self.dim = b0.attn.qkv.in_features
    self.hidden = b0.mlp.fc1.out_features
    self.num_heads = b0.attn.num_heads
    self.head_dim = self.dim // self.num_heads
    self.rank = b0.attn.qkv.rank
    for blk in blocks:
      self._check_block(blk)
      if not rowquant_supports(197, self.dim, self.rank, "layernorm") or not rowquant_supports(
          197, self.hidden, self.rank, "gelu"):
        raise ValueError("unsupported widths / rank for the fused producers")
    self._plans: dict[tuple, _Plan] = {}

  @staticmethod
  def _check_block(blk) -> None:
    ident = (nn.Identity, nn.Dropout)  # dropout is the identity in eval mode (inference only)
    a, mlp = blk.attn, blk.mlp
    ok = (isinstance(blk.norm1, nn.LayerNorm) and isinstance(blk.norm2, nn.LayerNorm)
          and all(isinstance(m, ident) for m in (blk.ls1, blk.ls2, blk.drop_path1, blk.drop_path2,
                                                 a.q_norm, a.k_norm, a.norm, a.proj_drop,
                                                 mlp.drop1, mlp.norm, mlp.drop2))
          and getattr(a, "gate", None) is None and isinstance(mlp.act, nn.GELU)
          and getattr(mlp.act, "approximate", "none") == "none"
          and all(_is_svdq(m) for m in (a.qkv, a.proj, mlp.fc1, mlp.fc2))
          and blk.norm1.weight is not None and blk.norm1.bias is not None)
    if not ok:
      raise ValueError("FusedSVDQBlocks supports plain timm ViT blocks (pre-norm, no layer scale, "
                       "exact GELU) with SVDQW4A4Linear attention / MLP linears.")

  def _plan(self, m: int, device) -> _Plan:
    key = (m, device.index)
    plan = self._plans.get(key)
    if plan is None:
      plan = self._plans[key] = _Plan(self, m, device)
    return plan

  @torch.no_grad()
  def forward(self, x: torch.Tensor) -> torch.Tensor:
    b, n, c = x.shape
    m = b * n
    assert not self.training, "FusedSVDQBlocks is inference only"
    assert x.dtype == torch.bfloat16 and c == self.dim
    x = x.contiguous()
    pl = self._plan(m, x.device)
    hh, nh, hd = pl.h, self.num_heads, self.head_dim
    qc, sc, dc = (_p(t) for t in pl.q_c)
    qh, sh, dh = (_p(t) for t in pl.q_h)
    p_h, p_qkv, p_proj, p_fc1, p_fc2 = (_p(t) for t in (pl.h, pl.qkv, pl.proj, pl.fc1, pl.fc2))
    x_in = _p(x)
    for i, blk in enumerate(self.blocks):
      lin = pl.layers[i]
      g1, b1 = _p(blk.norm1.weight), _p(blk.norm1.bias)
      rs, pd = _p(lin["qkv"].pack.rsmooth), _p(lin["qkv"].pack.lora_down_t)
      if i == 0:  # LayerNorm 1 of the embeddings
        pl.k_ln(x_in, 0, 0, g1, b1, rs, pd, qc, sc, dc)
      else:  # h += fc2 output of the previous block; LayerNorm 1
        pl.k_ln_res(p_h, p_fc2, p_h, g1, b1, rs, pd, qc, sc, dc)
      lin["qkv"].gemm(qc, sc, dc, p_qkv)
      q, k, v = pl.qkv.view(b, n, 3, nh, hd).permute(2, 0, 3, 1, 4).unbind(0)
      o = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(m, c)
      if not o.is_contiguous():
        o = o.contiguous()
      pr = lin["proj"].pack
      pl.k_plain(_p(o), 0, 0, 0, 0, _p(pr.rsmooth), _p(pr.lora_down_t), qc, sc, dc)
      lin["proj"].gemm(qc, sc, dc, p_proj)
      f1 = lin["fc1"].pack
      # h = (embeddings or h) + attention branch; LayerNorm 2
      pl.k_ln_res(x_in if i == 0 else p_h, p_proj, p_h, _p(blk.norm2.weight), _p(blk.norm2.bias),
                  _p(f1.rsmooth), _p(f1.lora_down_t), qc, sc, dc)
      lin["fc1"].gemm(qc, sc, dc, p_fc1)
      f2 = lin["fc2"].pack
      pl.k_gelu(p_fc1, 0, 0, pl.p_gelu_tab, 0, _p(f2.rsmooth), _p(f2.lora_down_t), qh, sh, dh)
      lin["fc2"].gemm(qh, sh, dh, p_fc2)
    return (hh + pl.fc2).view(b, n, c)


def apply_fused_runtime(model: nn.Module, *, patch_embed_gemm: bool = True) -> nn.Module:
  """Install :class:`FusedSVDQBlocks` on a SVDQ-quantized timm ViT (in place) and return it."""

  if not isinstance(model.blocks, FusedSVDQBlocks):
    model.blocks = FusedSVDQBlocks(model.blocks).train(model.blocks.training)
  if patch_embed_gemm:
    patch_embed_as_gemm(model)
  return model


__all__ = ["FusedSVDQBlocks", "apply_fused_runtime", "patch_embed_as_gemm"]
