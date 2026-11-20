"""Tensor layouts of the TileLang SVDQ W4A4 runtime (tcgen05 path, Jetson Thor / SM100 family).

Weights reuse the CuTe pack of :func:`~cache_dit.quantization.svdquant.packing.
convert_svdq_nvfp4_pack_to_cute` unchanged:

* NVFP4 codes ``uint8 [rows, K / 2]``, row-major, low nibble = even ``k``;
* NVFP4 scale factors as a flat buffer of CUTLASS ``Sm1xxBlkScaledConfig<16>`` 128x4 atoms
  (512 B per 128 rows x 64 K):
  ``off(r, g) = (r // 128) * (K / 16 * 128) + (g // 4) * 512 + 16 * (r % 32) + 4 * ((r // 32) % 4)
  + g % 4`` with ``g = k // 16``. Read as ``uint32 [ceil(rows / 128) * K / 64, 128]`` every row is
  one atom, exactly the ``tcgen05.cp.32x128b.warpx4`` source order, so a 256-K stage is one 2 KB TMA box.

Activations produced by the TileLang quantizer use the same row-major code / atom layout (instead
of the SM120 v1 MMA-fragment pack, which cannot be TMA-loaded), so no 256-row padding is required:
TMA zero-fills tail rows on load and clips them on store.

INT4 uses row-major two's-complement nibbles ``[rows, K / 2]`` and group scales
``[K / 64, rows_pad]`` (group-major, contiguous along rows) in the model dtype.

The low-rank operands are row-major 16-bit ``[rows, R_pad]`` with ``R_pad = ceil(R / 64) * 64``: one
64-rank chunk is one 128-byte row, the same stage geometry as one 256-element NVFP4 K stage.
"""

from __future__ import annotations

import torch

E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E2M1_BOUNDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)


def ceil_div(a: int, b: int) -> int:
  return -(-a // b)


def rank_pad(rank: int) -> int:
  """Padded LoRA rank used by the TileLang kernels (multiple of 64; 0 stays 0)."""

  return ceil_div(rank, 64) * 64 if rank > 0 else 0


# ----------------------------------------------------------------------------------------------
# Scale-factor atoms
# ----------------------------------------------------------------------------------------------
def sf_atom_bytes(rows: int, k: int, group: int = 16) -> int:
  """Byte size of the 128x4-atom scale buffer of a ``[rows, k]`` NVFP4 tensor."""

  assert k % (4 * group) == 0, (k, group)
  return ceil_div(rows, 128) * 128 * (k // group)


def _atom_offsets(rows_pad: int, groups: int, device) -> torch.Tensor:
  r = torch.arange(rows_pad, device=device).view(-1, 1)
  g = torch.arange(groups, device=device).view(1, -1)
  return (r // 128) * (groups * 128) + (g // 4) * 512 + 16 * (r % 32) + 4 * ((r // 32) % 4) + g % 4


def pack_sf_atoms(sf: torch.Tensor) -> torch.Tensor:
  """Logical scales ``[rows, G]`` (fp8 e4m3 or uint8) -> flat atom buffer (rows padded to 128)."""

  rows, groups = sf.shape
  assert groups % 4 == 0, groups
  rows_pad = ceil_div(rows, 128) * 128
  src = sf.view(torch.uint8) if sf.dtype != torch.uint8 else sf
  flat = torch.zeros(rows_pad * groups, dtype=torch.uint8, device=sf.device)
  off = _atom_offsets(rows_pad, groups, sf.device)[:rows]
  flat[off.reshape(-1)] = src.reshape(-1)
  return flat.view(torch.float8_e4m3fn)


def unpack_sf_atoms(flat: torch.Tensor, rows: int, groups: int) -> torch.Tensor:
  """Flat atom buffer -> logical ``[rows, G]`` float8_e4m3fn scales."""

  rows_pad = ceil_div(rows, 128) * 128
  src = flat.reshape(-1).view(torch.uint8)
  assert src.numel() == rows_pad * groups, (src.numel(), rows_pad, groups)
  off = _atom_offsets(rows_pad, groups, flat.device)[:rows]
  return src[off.reshape(-1)].view(rows, groups).view(torch.float8_e4m3fn)


# ----------------------------------------------------------------------------------------------
# 4-bit codes
# ----------------------------------------------------------------------------------------------
def unpack_nibbles(packed: torch.Tensor) -> torch.Tensor:
  """``uint8 [rows, K / 2]`` -> ``uint8 [rows, K]`` nibble codes (low nibble = even element)."""

  b = packed.view(torch.uint8)
  return torch.stack([b & 0xF, b >> 4], dim=-1).reshape(b.shape[0], b.shape[1] * 2)


def pack_nibbles(codes: torch.Tensor) -> torch.Tensor:
  """``uint8 [rows, K]`` nibble codes -> ``uint8 [rows, K / 2]``."""

  c = codes.to(torch.uint8) & 0xF
  return (c[:, 0::2] | (c[:, 1::2] << 4)).contiguous()


def e2m1_decode(codes: torch.Tensor) -> torch.Tensor:
  """Nibble codes -> fp32 values of E2M1."""

  values = torch.tensor(E2M1_VALUES, dtype=torch.float32, device=codes.device)
  c = codes.long()
  mag = values[c & 7]
  return torch.where((c & 8) != 0, -mag, mag)


def e2m1_encode_rn(x: torch.Tensor) -> torch.Tensor:
  """fp32 -> E2M1 nibble codes with ``cvt.rn.satfinite.e2m1x2`` semantics (RN-even, saturate).

  The sign bit follows ``signbit`` so ``-0.0`` and negative values that round to zero map to the
  negative-zero code 8, like the hardware conversion. NaNs map to code 0 (callers mask them: they
  only appear where the block scale is zero).
  """

  bounds = torch.tensor(_E2M1_BOUNDS, dtype=torch.float32, device=x.device)
  a = x.abs().nan_to_num(0.0)
  mant = torch.bucketize(a, bounds)  # bounds[i-1] < a <= bounds[i]: ties round down
  # Ties where the upper neighbour has the even code round up: 0.75 -> 1.0, 1.75 -> 2.0, 3.5 -> 4.0.
  mant = mant + ((a == 0.75) | (a == 1.75) | (a == 3.5)).to(mant.dtype)
  sign = torch.signbit(x) & ~torch.isnan(x)
  return (mant | (sign.to(mant.dtype) << 3)).to(torch.uint8)


# ----------------------------------------------------------------------------------------------
# Low-rank operands
# ----------------------------------------------------------------------------------------------
def pad_rank(t: torch.Tensor, rank_padded: int) -> torch.Tensor:
  """Zero-pad the last (rank) dimension to ``rank_padded`` columns (contiguous result)."""

  rows, rank = t.shape
  if rank == rank_padded:
    return t.contiguous()
  out = torch.zeros(rows, rank_padded, dtype=t.dtype, device=t.device)
  out[:, :rank] = t
  return out


def fold_lora_up(proj_up: torch.Tensor,
                 wcscales: torch.Tensor | None,
                 alpha: float | None,
                 eps: float = 1e-30) -> tuple[torch.Tensor, torch.Tensor | None]:
  """Fold ``1 / (alpha * wcscales[n])`` into the LoRA-up rows (NVFP4 TMEM-accumulator fusion).

  ``out = s[n] * P + L`` with ``s = alpha * wcscales`` becomes ``s[n] * (P + D @ (L1 / s)^T)``, so
  the BF16 LoRA MMAs accumulate into the same FP32 TMEM tile as the NVFP4 MMAs and the epilogue
  multiplies once. ``|s|`` is clamped to ``eps`` (with the clamped value also used in the epilogue,
  which keeps the product exact for all-zero channels).

  :returns: ``(folded proj_up [N, R_pad] in proj_up.dtype, fp32 epilogue scale [N] or None)``.
  """

  n = proj_up.shape[0]
  a = 1.0 if alpha is None else float(alpha)
  if wcscales is None and a == 1.0:
    return pad_rank(proj_up, rank_pad(proj_up.shape[1])), None
  s = torch.full((n,), a, dtype=torch.float32, device=proj_up.device)
  if wcscales is not None:
    s = s * wcscales.float()
  s = torch.where(s.abs() < eps, torch.full_like(s, eps), s)
  folded = (proj_up.float() / s[:, None]).to(proj_up.dtype)
  return pad_rank(folded, rank_pad(proj_up.shape[1])), s.contiguous()


# ----------------------------------------------------------------------------------------------
# Native INT4 pack -> TileLang INT4 layout
# ----------------------------------------------------------------------------------------------
def _unpack_native_weight_nibbles(qweight: torch.Tensor) -> torch.Tensor:
  """Native fragment-packed 4-bit weight ``[N, K / 2]`` -> row-major ``uint8 [N, K / 2]``."""

  n, k2 = qweight.shape
  k = k2 * 2
  q = qweight.contiguous().view(dtype=torch.int32)
  q = q.reshape(n // 128, k // 64, 1, 8, 8, 4, 2, 2, 1)
  shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=q.device)
  nibbles = ((q.unsqueeze(-1) >> shifts) & 0xF).to(torch.uint8)
  nibbles = nibbles.permute(0, 3, 6, 4, 8, 1, 2, 7, 5, 9).contiguous().view(n, k)
  return (nibbles[..., 0::2] | (nibbles[..., 1::2] << 4)).contiguous()


def _unpack_native_group_scales(wscales: torch.Tensor, n: int) -> torch.Tensor:
  """Inverse of ``SVDQWeightPacker.pack_scale`` (warp_n=128) -> logical ``[N, G]``."""

  g = wscales.numel() // n
  s = wscales.reshape(n // 128, g, 1, 8, 4, 2, 2)  # (N/ws, G, nsp, nsl/4, 4, sps/2, 2)
  s = s.permute(0, 2, 3, 5, 4, 6, 1)  # -> (N/ws, nsp, nsl/4, sps/2, 4, 2, G)
  return s.contiguous().view(n, g)


def _unpack_native_lowrank(proj: torch.Tensor, down: bool) -> torch.Tensor:
  """Native packed LoRA factor -> row-major ``proj_up [N, R]`` / ``proj_down [K, R]``."""

  rows, rank = proj.shape
  if rank == 0:
    return proj.contiguous()
  packed = proj.view(rows // 16, rank // 16, 8, 4, 2, 2, 1, 2)
  packed = packed.permute(0, 1, 4, 2, 6, 5, 3, 7).contiguous().view(rows // 16, rank // 16, 16, 16)
  if down:
    logical = packed.permute(1, 2, 0, 3).contiguous().view(rank, rows)
    return logical.transpose(0, 1).contiguous()
  return packed.permute(0, 2, 1, 3).contiguous().view(rows, rank)


def _unpack_native_vector(vector: torch.Tensor | None, length: int) -> torch.Tensor | None:
  if vector is None:
    return None
  return vector.view(length // 128, 1, 1, 8, 4, 2, 2).permute(0, 2, 3, 5, 4, 1,
                                                                6).contiguous().view(length)


def convert_svdq_int4_pack_to_tilelang(
  qweight: torch.Tensor,
  wscales: torch.Tensor,
  proj_up: torch.Tensor,
  proj_down: torch.Tensor,
  bias: torch.Tensor | None,
  smooth_factor: torch.Tensor,
) -> dict[str, torch.Tensor | None]:
  """Convert a native INT4 SVDQ pack into the TileLang INT4 layout (one-time, load time).

  :returns: dict with ``qweight`` (row-major s4 nibbles ``[N, K / 2]``), ``wscales``
    (``[K / 64, N]``), ``proj_up`` ``[N, R]``, ``proj_down`` ``[K, R]``, ``bias`` ``[N]`` and
    ``smooth`` ``[K]`` (plain vectors in the model dtype).
  """

  n, k2 = qweight.shape
  k = k2 * 2
  if n % 128 != 0 or k % 128 != 0:
    raise ValueError(f"Expected N%128==0 and K%128==0, got N={n}, K={k}.")
  scales = _unpack_native_group_scales(wscales, n)  # [N, K/64]
  return {
    "qweight": _unpack_native_weight_nibbles(qweight),
    "wscales": scales.transpose(0, 1).contiguous(),
    "proj_up": _unpack_native_lowrank(proj_up, down=False),
    "proj_down": _unpack_native_lowrank(proj_down, down=True),
    "bias": _unpack_native_vector(bias, n),
    "smooth": _unpack_native_vector(smooth_factor, k),
  }
