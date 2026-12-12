"""Fused Triton kernels for Mistral-4 MLA:
- Zero-copy [B, S, H, D] interleaved YaRN RoPE + Llama-4 Q-scaling + fused K-RoPE/expand_kv + direct FlashAttention-2.
- Broadcast-safe [B, H, S, D] fallback with fused expand_kv when attention_mask is present or non-FA2 backend is used.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

import torch.nn.functional as F

try:
    from flash_attn import flash_attn_func as _flash_attn_func
    from flash_attn import flash_attn_varlen_func as _flash_attn_varlen_func
except Exception:
    _flash_attn_func = None
    _flash_attn_varlen_func = None

import weakref

_MONO_CACHE: tuple[weakref.ReferenceType[torch.Tensor], int, bool] | None = None


def _is_monotonic_pos_ids(position_ids: torch.Tensor | None) -> bool:
    global _MONO_CACHE
    if position_ids is None or position_ids.ndim < 2 or position_ids.shape[-1] <= 1:
        return True
    ver = position_ids._version
    if _MONO_CACHE is not None and _MONO_CACHE[0]() is position_ids and _MONO_CACHE[1] == ver:
        return _MONO_CACHE[2]
    mono = bool((position_ids[..., 1:] > position_ids[..., :-1]).all().item())
    _MONO_CACHE = (weakref.ref(position_ids), ver, mono)
    return mono


# ---------------------------------------------------------------------------
# Zero-copy [B, S, H, D] kernels (for direct FlashAttention-2)
# ---------------------------------------------------------------------------

@triton.jit
def _mla_q_rope_scale_bshd_fwd_kernel(
    q_in_ptr,       # [B, S, H, NOPE + 2*HALF_ROPE] contiguous
    cos_ptr,        # [Bc, S, 2*HALF_ROPE] contiguous
    sin_ptr,        # [Bc, S, 2*HALF_ROPE] contiguous
    pos_ptr,        # [Bp, S] contiguous
    q_out_ptr,      # [B, S, H, NOPE + 2*HALF_ROPE] contiguous
    S,
    H,
    cs_b_stride,    # 0 if Bc == 1 else S * 2 * HALF_ROPE
    pos_b_stride,   # 0 if Bp == 1 else S
    beta,
    orig_max_pos,
    HAS_L4_SCALE: tl.constexpr,
    NOPE: tl.constexpr,
    HALF_ROPE: tl.constexpr,
):
    bs = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    s_i64 = S.to(tl.int64)
    h_i64 = H.to(tl.int64)
    b = bs // s_i64
    s = bs - b * s_i64

    if HAS_L4_SCALE:
        pos = tl.load(pos_ptr + b * pos_b_stride.to(tl.int64) + s).to(tl.float32)
        l4_scale = 1.0 + beta * tl.log(1.0 + tl.floor(pos / orig_max_pos))
    else:
        l4_scale = 1.0

    head_dim = NOPE + 2 * HALF_ROPE
    base = (bs * h_i64 + h) * head_dim

    offs_nope = tl.arange(0, NOPE)
    q_pass = tl.load(q_in_ptr + base + offs_nope).to(tl.float32)
    if HAS_L4_SCALE:
        q_pass = q_pass * l4_scale
    tl.store(q_out_ptr + base + offs_nope, q_pass.to(q_out_ptr.dtype.element_ty))

    offs_h = tl.arange(0, HALF_ROPE)
    q_even = tl.load(q_in_ptr + base + NOPE + 2 * offs_h).to(tl.float32)
    q_odd = tl.load(q_in_ptr + base + NOPE + 2 * offs_h + 1).to(tl.float32)

    cs_base = b * cs_b_stride.to(tl.int64) + s * (2 * HALF_ROPE)
    cos0 = tl.load(cos_ptr + cs_base + offs_h).to(tl.float32)
    sin0 = tl.load(sin_ptr + cs_base + offs_h).to(tl.float32)

    out0 = q_even * cos0 - q_odd * sin0
    out1 = q_odd * cos0 + q_even * sin0
    if HAS_L4_SCALE:
        out0 = out0 * l4_scale
        out1 = out1 * l4_scale
    tl.store(q_out_ptr + base + NOPE + offs_h, out0.to(q_out_ptr.dtype.element_ty))
    tl.store(q_out_ptr + base + NOPE + HALF_ROPE + offs_h, out1.to(q_out_ptr.dtype.element_ty))


@triton.jit
def _mla_q_rope_scale_bshd_bwd_kernel(
    dout_ptr,       # [B, S, H, NOPE + 2*HALF_ROPE] contiguous
    cos_ptr,
    sin_ptr,
    pos_ptr,
    dq_in_ptr,      # [B, S, H, NOPE + 2*HALF_ROPE] contiguous
    S,
    H,
    cs_b_stride,
    pos_b_stride,
    beta,
    orig_max_pos,
    HAS_L4_SCALE: tl.constexpr,
    NOPE: tl.constexpr,
    HALF_ROPE: tl.constexpr,
):
    bs = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    s_i64 = S.to(tl.int64)
    h_i64 = H.to(tl.int64)
    b = bs // s_i64
    s = bs - b * s_i64

    if HAS_L4_SCALE:
        pos = tl.load(pos_ptr + b * pos_b_stride.to(tl.int64) + s).to(tl.float32)
        l4_scale = 1.0 + beta * tl.log(1.0 + tl.floor(pos / orig_max_pos))
    else:
        l4_scale = 1.0

    head_dim = NOPE + 2 * HALF_ROPE
    base = (bs * h_i64 + h) * head_dim

    offs_nope = tl.arange(0, NOPE)
    dq_pass = tl.load(dout_ptr + base + offs_nope).to(tl.float32)
    if HAS_L4_SCALE:
        dq_pass = dq_pass * l4_scale
    tl.store(dq_in_ptr + base + offs_nope, dq_pass.to(dq_in_ptr.dtype.element_ty))

    offs_h = tl.arange(0, HALF_ROPE)
    do0 = tl.load(dout_ptr + base + NOPE + offs_h).to(tl.float32)
    do1 = tl.load(dout_ptr + base + NOPE + HALF_ROPE + offs_h).to(tl.float32)
    if HAS_L4_SCALE:
        do0 = do0 * l4_scale
        do1 = do1 * l4_scale

    cs_base = b * cs_b_stride.to(tl.int64) + s * (2 * HALF_ROPE)
    cos0 = tl.load(cos_ptr + cs_base + offs_h).to(tl.float32)
    sin0 = tl.load(sin_ptr + cs_base + offs_h).to(tl.float32)

    dq_even = do0 * cos0 + do1 * sin0
    dq_odd = -do0 * sin0 + do1 * cos0
    tl.store(dq_in_ptr + base + NOPE + 2 * offs_h, dq_even.to(dq_in_ptr.dtype.element_ty))
    tl.store(dq_in_ptr + base + NOPE + 2 * offs_h + 1, dq_odd.to(dq_in_ptr.dtype.element_ty))


@triton.jit
def _mla_kv_rope_expand_bshd_fwd_kernel(
    kv_in_ptr,      # [B, S, H, NOPE + VDIM] contiguous
    krot_in_ptr,    # [B, S, 2*HALF_ROPE] contiguous (raw un-rotated k_rot)
    cos_ptr,        # [Bc, S, 2*HALF_ROPE] contiguous
    sin_ptr,        # [Bc, S, 2*HALF_ROPE] contiguous
    k_out_ptr,      # [B, S, H, NOPE + 2*HALF_ROPE] contiguous
    v_out_ptr,      # [B, S, H, VDIM] contiguous
    S,
    H,
    cs_b_stride,
    NOPE: tl.constexpr,
    HALF_ROPE: tl.constexpr,
    VDIM: tl.constexpr,
):
    bs = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    s_i64 = S.to(tl.int64)
    h_i64 = H.to(tl.int64)
    b = bs // s_i64
    s = bs - b * s_i64

    in_base = (bs * h_i64 + h) * (NOPE + VDIM)
    k_base = (bs * h_i64 + h) * (NOPE + 2 * HALF_ROPE)
    v_base = (bs * h_i64 + h) * VDIM

    offs_n = tl.arange(0, NOPE)
    tl.store(k_out_ptr + k_base + offs_n, tl.load(kv_in_ptr + in_base + offs_n))

    offs_v = tl.arange(0, VDIM)
    tl.store(v_out_ptr + v_base + offs_v, tl.load(kv_in_ptr + in_base + NOPE + offs_v))

    offs_h = tl.arange(0, HALF_ROPE)
    kr_base = bs * (2 * HALF_ROPE)
    k_even = tl.load(krot_in_ptr + kr_base + 2 * offs_h).to(tl.float32)
    k_odd = tl.load(krot_in_ptr + kr_base + 2 * offs_h + 1).to(tl.float32)
    cs_base = b * cs_b_stride.to(tl.int64) + s * (2 * HALF_ROPE)
    cos0 = tl.load(cos_ptr + cs_base + offs_h).to(tl.float32)
    sin0 = tl.load(sin_ptr + cs_base + offs_h).to(tl.float32)
    out0 = k_even * cos0 - k_odd * sin0
    out1 = k_odd * cos0 + k_even * sin0
    tl.store(k_out_ptr + k_base + NOPE + offs_h, out0.to(k_out_ptr.dtype.element_ty))
    tl.store(k_out_ptr + k_base + NOPE + HALF_ROPE + offs_h, out1.to(k_out_ptr.dtype.element_ty))


@triton.jit
def _mla_kv_expand_bshd_bwd_kv_kernel(
    dk_ptr,         # [B, S, H, NOPE + 2*HALF_ROPE] contiguous
    dv_ptr,         # [B, S, H, VDIM] contiguous
    dkv_in_ptr,     # [B, S, H, NOPE + VDIM] contiguous
    H,
    NOPE: tl.constexpr,
    HALF_ROPE: tl.constexpr,
    VDIM: tl.constexpr,
):
    bs = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    h_i64 = H.to(tl.int64)
    in_base = (bs * h_i64 + h) * (NOPE + VDIM)
    k_base = (bs * h_i64 + h) * (NOPE + 2 * HALF_ROPE)
    v_base = (bs * h_i64 + h) * VDIM

    offs_n = tl.arange(0, NOPE)
    tl.store(dkv_in_ptr + in_base + offs_n, tl.load(dk_ptr + k_base + offs_n))
    offs_v = tl.arange(0, VDIM)
    tl.store(dkv_in_ptr + in_base + NOPE + offs_v, tl.load(dv_ptr + v_base + offs_v))


@triton.jit
def _mla_kv_rope_expand_bshd_bwd_krot_kernel(
    dk_ptr,         # [B, S, H, NOPE + 2*HALF_ROPE] contiguous
    cos_ptr,
    sin_ptr,
    dkrot_in_ptr,   # [B, S, 2*HALF_ROPE] contiguous
    S,
    cs_b_stride,
    H: tl.constexpr,
    NOPE: tl.constexpr,
    HALF_ROPE: tl.constexpr,
):
    bs = tl.program_id(0).to(tl.int64)
    s_i64 = S.to(tl.int64)
    b = bs // s_i64
    s = bs - b * s_i64

    offs_h = tl.arange(0, HALF_ROPE)
    acc0 = tl.zeros((HALF_ROPE,), dtype=tl.float32)
    acc1 = tl.zeros((HALF_ROPE,), dtype=tl.float32)
    row_base = bs * H * (NOPE + 2 * HALF_ROPE)
    for h in range(H):
        k_base = row_base + h * (NOPE + 2 * HALF_ROPE) + NOPE
        acc0 += tl.load(dk_ptr + k_base + offs_h).to(tl.float32)
        acc1 += tl.load(dk_ptr + k_base + HALF_ROPE + offs_h).to(tl.float32)

    cs_base = b * cs_b_stride.to(tl.int64) + s * (2 * HALF_ROPE)
    cos0 = tl.load(cos_ptr + cs_base + offs_h).to(tl.float32)
    sin0 = tl.load(sin_ptr + cs_base + offs_h).to(tl.float32)
    dk_even = acc0 * cos0 + acc1 * sin0
    dk_odd = -acc0 * sin0 + acc1 * cos0

    out_base = bs * (2 * HALF_ROPE)
    tl.store(dkrot_in_ptr + out_base + 2 * offs_h, dk_even.to(dkrot_in_ptr.dtype.element_ty))
    tl.store(dkrot_in_ptr + out_base + 2 * offs_h + 1, dk_odd.to(dkrot_in_ptr.dtype.element_ty))


# ---------------------------------------------------------------------------
# Broadcast-safe [B, H, S, D] fallback kernels (when attention_mask or non-FA2)
# ---------------------------------------------------------------------------

@triton.jit
def _mla_q_rope_scale_fwd_kernel(
    q_in_ptr,
    cos_ptr,
    sin_ptr,
    pos_ptr,
    q_out_ptr,
    S,
    H,
    cs_b_stride,
    pos_b_stride,
    beta,
    orig_max_pos,
    HAS_L4_SCALE: tl.constexpr,
    NOPE: tl.constexpr,
    HALF_ROPE: tl.constexpr,
):
    bs = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    s_i64 = S.to(tl.int64)
    h_i64 = H.to(tl.int64)
    b = bs // s_i64
    s = bs - b * s_i64

    if HAS_L4_SCALE:
        pos = tl.load(pos_ptr + b * pos_b_stride.to(tl.int64) + s).to(tl.float32)
        l4_scale = 1.0 + beta * tl.log(1.0 + tl.floor(pos / orig_max_pos))
    else:
        l4_scale = 1.0

    head_dim = NOPE + 2 * HALF_ROPE
    in_base = (bs * h_i64 + h) * head_dim
    out_base = ((b * h_i64 + h) * s_i64 + s) * head_dim

    offs_nope = tl.arange(0, NOPE)
    q_pass = tl.load(q_in_ptr + in_base + offs_nope).to(tl.float32)
    if HAS_L4_SCALE:
        q_pass = q_pass * l4_scale
    tl.store(q_out_ptr + out_base + offs_nope, q_pass.to(q_out_ptr.dtype.element_ty))

    offs_h = tl.arange(0, HALF_ROPE)
    q_even = tl.load(q_in_ptr + in_base + NOPE + 2 * offs_h).to(tl.float32)
    q_odd = tl.load(q_in_ptr + in_base + NOPE + 2 * offs_h + 1).to(tl.float32)

    cs_base = b * cs_b_stride.to(tl.int64) + s * (2 * HALF_ROPE)
    cos0 = tl.load(cos_ptr + cs_base + offs_h).to(tl.float32)
    sin0 = tl.load(sin_ptr + cs_base + offs_h).to(tl.float32)

    out0 = q_even * cos0 - q_odd * sin0
    out1 = q_odd * cos0 + q_even * sin0
    if HAS_L4_SCALE:
        out0 = out0 * l4_scale
        out1 = out1 * l4_scale
    tl.store(q_out_ptr + out_base + NOPE + offs_h, out0.to(q_out_ptr.dtype.element_ty))
    tl.store(q_out_ptr + out_base + NOPE + HALF_ROPE + offs_h, out1.to(q_out_ptr.dtype.element_ty))


@triton.jit
def _mla_q_rope_scale_bwd_kernel(
    dout_ptr,
    cos_ptr,
    sin_ptr,
    pos_ptr,
    dq_in_ptr,
    S,
    H,
    cs_b_stride,
    pos_b_stride,
    beta,
    orig_max_pos,
    HAS_L4_SCALE: tl.constexpr,
    NOPE: tl.constexpr,
    HALF_ROPE: tl.constexpr,
):
    bs = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    s_i64 = S.to(tl.int64)
    h_i64 = H.to(tl.int64)
    b = bs // s_i64
    s = bs - b * s_i64

    if HAS_L4_SCALE:
        pos = tl.load(pos_ptr + b * pos_b_stride.to(tl.int64) + s).to(tl.float32)
        l4_scale = 1.0 + beta * tl.log(1.0 + tl.floor(pos / orig_max_pos))
    else:
        l4_scale = 1.0

    head_dim = NOPE + 2 * HALF_ROPE
    in_base = (bs * h_i64 + h) * head_dim
    out_base = ((b * h_i64 + h) * s_i64 + s) * head_dim

    offs_nope = tl.arange(0, NOPE)
    dq_pass = tl.load(dout_ptr + out_base + offs_nope).to(tl.float32)
    if HAS_L4_SCALE:
        dq_pass = dq_pass * l4_scale
    tl.store(dq_in_ptr + in_base + offs_nope, dq_pass.to(dq_in_ptr.dtype.element_ty))

    offs_h = tl.arange(0, HALF_ROPE)
    do0 = tl.load(dout_ptr + out_base + NOPE + offs_h).to(tl.float32)
    do1 = tl.load(dout_ptr + out_base + NOPE + HALF_ROPE + offs_h).to(tl.float32)
    if HAS_L4_SCALE:
        do0 = do0 * l4_scale
        do1 = do1 * l4_scale

    cs_base = b * cs_b_stride.to(tl.int64) + s * (2 * HALF_ROPE)
    cos0 = tl.load(cos_ptr + cs_base + offs_h).to(tl.float32)
    sin0 = tl.load(sin_ptr + cs_base + offs_h).to(tl.float32)

    dq_even = do0 * cos0 + do1 * sin0
    dq_odd = -do0 * sin0 + do1 * cos0
    tl.store(dq_in_ptr + in_base + NOPE + 2 * offs_h, dq_even.to(dq_in_ptr.dtype.element_ty))
    tl.store(dq_in_ptr + in_base + NOPE + 2 * offs_h + 1, dq_odd.to(dq_in_ptr.dtype.element_ty))


@triton.jit
def _mla_k_rope_fwd_kernel(
    k_in_ptr,
    cos_ptr,
    sin_ptr,
    k_out_ptr,
    S,
    cs_b_stride,
    HALF_ROPE: tl.constexpr,
):
    bs = tl.program_id(0).to(tl.int64)
    s_i64 = S.to(tl.int64)
    b = bs // s_i64
    s = bs - b * s_i64
    base = bs * (2 * HALF_ROPE)
    cs_base = b * cs_b_stride.to(tl.int64) + s * (2 * HALF_ROPE)
    offs_h = tl.arange(0, HALF_ROPE)
    k_even = tl.load(k_in_ptr + base + 2 * offs_h).to(tl.float32)
    k_odd = tl.load(k_in_ptr + base + 2 * offs_h + 1).to(tl.float32)
    cos0 = tl.load(cos_ptr + cs_base + offs_h).to(tl.float32)
    sin0 = tl.load(sin_ptr + cs_base + offs_h).to(tl.float32)
    out0 = k_even * cos0 - k_odd * sin0
    out1 = k_odd * cos0 + k_even * sin0
    tl.store(k_out_ptr + base + offs_h, out0.to(k_out_ptr.dtype.element_ty))
    tl.store(k_out_ptr + base + HALF_ROPE + offs_h, out1.to(k_out_ptr.dtype.element_ty))


@triton.jit
def _mla_k_rope_bwd_kernel(
    dk_out_ptr,
    cos_ptr,
    sin_ptr,
    dk_in_ptr,
    S,
    cs_b_stride,
    HALF_ROPE: tl.constexpr,
):
    bs = tl.program_id(0).to(tl.int64)
    s_i64 = S.to(tl.int64)
    b = bs // s_i64
    s = bs - b * s_i64
    base = bs * (2 * HALF_ROPE)
    cs_base = b * cs_b_stride.to(tl.int64) + s * (2 * HALF_ROPE)
    offs_h = tl.arange(0, HALF_ROPE)
    do0 = tl.load(dk_out_ptr + base + offs_h).to(tl.float32)
    do1 = tl.load(dk_out_ptr + base + HALF_ROPE + offs_h).to(tl.float32)
    cos0 = tl.load(cos_ptr + cs_base + offs_h).to(tl.float32)
    sin0 = tl.load(sin_ptr + cs_base + offs_h).to(tl.float32)
    dk_even = do0 * cos0 + do1 * sin0
    dk_odd = -do0 * sin0 + do1 * cos0
    tl.store(dk_in_ptr + base + 2 * offs_h, dk_even.to(dk_in_ptr.dtype.element_ty))
    tl.store(dk_in_ptr + base + 2 * offs_h + 1, dk_odd.to(dk_in_ptr.dtype.element_ty))


# ---------------------------------------------------------------------------
# Autograd Functions
# ---------------------------------------------------------------------------

def _cs_b_stride(cos: torch.Tensor, S: int, rope_dim: int) -> int:
    return 0 if cos.shape[0] == 1 else S * rope_dim


def _pos_b_stride(pos: torch.Tensor | None, S: int) -> int:
    if pos is None or pos.shape[0] == 1:
        return 0
    return S


class _FusedMLAQRoPEScaleBSHD(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q_in, cos, sin, position_ids, beta, orig_max_pos, nope_dim, rope_dim):
        q_c = q_in.contiguous()
        cos_c = cos.contiguous()
        sin_c = sin.contiguous()
        B, S, H, _ = q_c.shape
        has_l4 = beta is not None and orig_max_pos is not None and position_ids is not None
        pos_c = position_ids.contiguous() if has_l4 else q_c.new_empty((1,), dtype=torch.int64)
        cs_bs = _cs_b_stride(cos_c, S, rope_dim)
        pos_bs = _pos_b_stride(position_ids if has_l4 else None, S)
        q_out = torch.empty_like(q_c)
        _mla_q_rope_scale_bshd_fwd_kernel[(B * S, H)](
            q_c, cos_c, sin_c, pos_c, q_out, S, H, cs_bs, pos_bs,
            float(beta) if has_l4 else 0.0, float(orig_max_pos) if has_l4 else 1.0,
            HAS_L4_SCALE=has_l4, NOPE=nope_dim, HALF_ROPE=rope_dim // 2, num_warps=4,
        )
        ctx.save_for_backward(cos_c, sin_c, pos_c)
        ctx.meta = (B, S, H, cs_bs, pos_bs, beta, orig_max_pos, has_l4, nope_dim, rope_dim)
        return q_out

    @staticmethod
    def backward(ctx, dout):
        cos_c, sin_c, pos_c = ctx.saved_tensors
        B, S, H, cs_bs, pos_bs, beta, orig_max_pos, has_l4, nope_dim, rope_dim = ctx.meta
        dout_c = dout.contiguous()
        dq_in = torch.empty_like(dout_c)
        _mla_q_rope_scale_bshd_bwd_kernel[(B * S, H)](
            dout_c, cos_c, sin_c, pos_c, dq_in, S, H, cs_bs, pos_bs,
            float(beta) if has_l4 else 0.0, float(orig_max_pos) if has_l4 else 1.0,
            HAS_L4_SCALE=has_l4, NOPE=nope_dim, HALF_ROPE=rope_dim // 2, num_warps=4,
        )
        return dq_in, None, None, None, None, None, None, None


class _FusedMLAKVRoPEExpandBSHD(torch.autograd.Function):
    @staticmethod
    def forward(ctx, kv_proj_out, k_rot, cos, sin, num_heads, nope_dim, rope_dim, v_dim):
        kv_c = kv_proj_out.contiguous()
        kr_c = k_rot.contiguous()
        cos_c = cos.contiguous()
        sin_c = sin.contiguous()
        B, S = kv_c.shape[0], kv_c.shape[1]
        cs_bs = _cs_b_stride(cos_c, S, rope_dim)
        k_out = torch.empty((B, S, num_heads, nope_dim + rope_dim), device=kv_c.device, dtype=kv_c.dtype)
        v_out = torch.empty((B, S, num_heads, v_dim), device=kv_c.device, dtype=kv_c.dtype)
        _mla_kv_rope_expand_bshd_fwd_kernel[(B * S, num_heads)](
            kv_c, kr_c, cos_c, sin_c, k_out, v_out, S, num_heads, cs_bs,
            NOPE=nope_dim, HALF_ROPE=rope_dim // 2, VDIM=v_dim, num_warps=4,
        )
        ctx.save_for_backward(cos_c, sin_c)
        ctx.meta = (B, S, num_heads, cs_bs, nope_dim, rope_dim, v_dim, k_rot.shape)
        return k_out, v_out

    @staticmethod
    def backward(ctx, dk, dv):
        cos_c, sin_c = ctx.saved_tensors
        B, S, H, cs_bs, nope_dim, rope_dim, v_dim, krot_shape = ctx.meta
        dk_c = dk.contiguous()
        dv_c = dv.contiguous()
        dkv_in = torch.empty((B, S, H * (nope_dim + v_dim)), device=dk_c.device, dtype=dk_c.dtype)
        dkrot_in = torch.empty(krot_shape, device=dk_c.device, dtype=dk_c.dtype)
        _mla_kv_expand_bshd_bwd_kv_kernel[(B * S, H)](
            dk_c, dv_c, dkv_in, H, NOPE=nope_dim, HALF_ROPE=rope_dim // 2, VDIM=v_dim, num_warps=4,
        )
        _mla_kv_rope_expand_bshd_bwd_krot_kernel[(B * S,)](
            dk_c, cos_c, sin_c, dkrot_in, S, cs_bs, H=H, NOPE=nope_dim, HALF_ROPE=rope_dim // 2, num_warps=4,
        )
        return dkv_in, dkrot_in, None, None, None, None, None, None


class _FusedMLAQRoPEScale(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q_in, cos, sin, position_ids, beta, orig_max_pos, nope_dim, rope_dim):
        q_c = q_in.contiguous()
        cos_c = cos.contiguous()
        sin_c = sin.contiguous()
        B, S, H, D = q_c.shape
        has_l4 = beta is not None and orig_max_pos is not None and position_ids is not None
        pos_c = position_ids.contiguous() if has_l4 else q_c.new_empty((1,), dtype=torch.int64)
        cs_bs = _cs_b_stride(cos_c, S, rope_dim)
        pos_bs = _pos_b_stride(position_ids if has_l4 else None, S)
        q_out = torch.empty((B, H, S, D), device=q_c.device, dtype=q_c.dtype)
        _mla_q_rope_scale_fwd_kernel[(B * S, H)](
            q_c, cos_c, sin_c, pos_c, q_out, S, H, cs_bs, pos_bs,
            float(beta) if has_l4 else 0.0, float(orig_max_pos) if has_l4 else 1.0,
            HAS_L4_SCALE=has_l4, NOPE=nope_dim, HALF_ROPE=rope_dim // 2, num_warps=4,
        )
        ctx.save_for_backward(cos_c, sin_c, pos_c)
        ctx.meta = (B, S, H, D, cs_bs, pos_bs, beta, orig_max_pos, has_l4, nope_dim, rope_dim)
        return q_out

    @staticmethod
    def backward(ctx, dout):
        cos_c, sin_c, pos_c = ctx.saved_tensors
        B, S, H, D, cs_bs, pos_bs, beta, orig_max_pos, has_l4, nope_dim, rope_dim = ctx.meta
        dout_c = dout.contiguous()
        dq_in = torch.empty((B, S, H, D), device=dout_c.device, dtype=dout_c.dtype)
        _mla_q_rope_scale_bwd_kernel[(B * S, H)](
            dout_c, cos_c, sin_c, pos_c, dq_in, S, H, cs_bs, pos_bs,
            float(beta) if has_l4 else 0.0, float(orig_max_pos) if has_l4 else 1.0,
            HAS_L4_SCALE=has_l4, NOPE=nope_dim, HALF_ROPE=rope_dim // 2, num_warps=4,
        )
        return dq_in, None, None, None, None, None, None, None


class _FusedMLAKRoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, k_in, cos, sin, rope_dim):
        k_c = k_in.contiguous()
        cos_c = cos.contiguous()
        sin_c = sin.contiguous()
        B, _, S, _ = k_c.shape
        cs_bs = _cs_b_stride(cos_c, S, rope_dim)
        k_out = torch.empty_like(k_c)
        _mla_k_rope_fwd_kernel[(B * S,)](
            k_c, cos_c, sin_c, k_out, S, cs_bs, HALF_ROPE=rope_dim // 2, num_warps=2
        )
        ctx.save_for_backward(cos_c, sin_c)
        ctx.meta = (B, S, cs_bs, rope_dim)
        return k_out

    @staticmethod
    def backward(ctx, dk_out):
        cos_c, sin_c = ctx.saved_tensors
        B, S, cs_bs, rope_dim = ctx.meta
        dk_c = dk_out.contiguous()
        dk_in = torch.empty_like(dk_c)
        _mla_k_rope_bwd_kernel[(B * S,)](
            dk_c, cos_c, sin_c, dk_in, S, cs_bs, HALF_ROPE=rope_dim // 2, num_warps=2
        )
        return dk_in, None, None, None


def fused_mla_q_rope_scale(
    q_states: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.Tensor | None,
    beta: float | None,
    orig_max_pos: int | None,
    nope_dim: int,
    rope_dim: int,
) -> torch.Tensor:
    return _FusedMLAQRoPEScale.apply(q_states, cos, sin, position_ids, beta, orig_max_pos, nope_dim, rope_dim)


def fused_mla_k_rope(
    k_rot: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rope_dim: int
) -> torch.Tensor:
    return _FusedMLAKRoPE.apply(k_rot, cos, sin, rope_dim)


def fused_mla_q_rope_scale_bshd(
    q_states: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.Tensor | None,
    beta: float | None,
    orig_max_pos: int | None,
    nope_dim: int,
    rope_dim: int,
) -> torch.Tensor:
    return _FusedMLAQRoPEScaleBSHD.apply(q_states, cos, sin, position_ids, beta, orig_max_pos, nope_dim, rope_dim)


def fused_mla_kv_rope_expand_bshd(
    kv_proj_out: torch.Tensor,
    k_rot: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    num_heads: int,
    nope_dim: int,
    rope_dim: int,
    v_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _FusedMLAKVRoPEExpandBSHD.apply(kv_proj_out, k_rot, cos, sin, num_heads, nope_dim, rope_dim, v_dim)



# ---------------------------------------------------------------------------
# Hybrid Native / Single-Kernel Triton Mistral4RMSNorm (Llama-mode FP32 var)
# ---------------------------------------------------------------------------

@triton.jit
def _neon_rmsnorm_fwd_kernel(x_ptr, w_ptr, y_ptr, rstd_ptr, eps, N: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, N)
    x = tl.load(x_ptr + row * N + offs).to(tl.float32)
    w = tl.load(w_ptr + offs).to(tl.float32)
    var = tl.sum(x * x, axis=0) / N
    rstd = tl.rsqrt(var + eps)
    tl.store(rstd_ptr + row, rstd)
    y = (x * rstd).to(x_ptr.dtype.element_ty).to(tl.float32) * w
    tl.store(y_ptr + row * N + offs, y.to(y_ptr.dtype.element_ty))


@triton.jit
def _neon_rmsnorm_bwd_kernel(dy_ptr, x_ptr, w_ptr, rstd_ptr, dx_ptr, dw_part_ptr, rows, N: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    grid = tl.num_programs(0).to(tl.int64)
    offs = tl.arange(0, N)
    w = tl.load(w_ptr + offs).to(tl.float32)
    dw_acc = tl.zeros((N,), dtype=tl.float32)
    row = pid
    while row < rows:
        base = row * N
        x = tl.load(x_ptr + base + offs).to(tl.float32)
        dy = tl.load(dy_ptr + base + offs).to(tl.float32)
        rstd = tl.load(rstd_ptr + row)
        x_norm_lowp = (x * rstd).to(x_ptr.dtype.element_ty).to(tl.float32)
        dw_acc += dy * x_norm_lowp
        m = dy * w
        c = tl.sum(m * x, axis=0) * (rstd * rstd / N)
        dx = rstd * (m - x * c)
        tl.store(dx_ptr + base + offs, dx.to(dx_ptr.dtype.element_ty))
        row += grid
    tl.store(dw_part_ptr + pid * N + offs, dw_acc)


class _NeonTritonRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor, eps: float):
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1]).contiguous()
        rows, N = x2d.shape
        y = torch.empty_like(x2d)
        rstd = torch.empty((rows,), device=x.device, dtype=torch.float32)
        _neon_rmsnorm_fwd_kernel[(rows,)](x2d, w, y, rstd, eps, N=N, num_warps=8)
        ctx.save_for_backward(x2d, w, rstd)
        ctx.orig_shape = orig_shape
        return y.view(orig_shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x2d, w, rstd = ctx.saved_tensors
        rows, N = x2d.shape
        dy2d = dy.reshape(-1, N).contiguous()
        dx = torch.empty_like(x2d)
        ctas = min(rows, 148)
        dw_part = torch.empty((ctas, N), device=x2d.device, dtype=torch.float32)
        _neon_rmsnorm_bwd_kernel[(ctas,)](dy2d, x2d, w, rstd, dx, dw_part, rows, N=N, num_warps=8)
        dw = dw_part.sum(dim=0).to(w.dtype)
        return dx.view(ctx.orig_shape), dw, None




@triton.jit
def _neon_add_rmsnorm_fwd_kernel(x_ptr, res_ptr, w_ptr, h_ptr, y_ptr, rstd_ptr, eps, N: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, N)
    base = row * N + offs
    h = (tl.load(x_ptr + base).to(tl.float32) + tl.load(res_ptr + base).to(tl.float32)).to(h_ptr.dtype.element_ty)
    tl.store(h_ptr + base, h)
    hf = h.to(tl.float32)
    w = tl.load(w_ptr + offs).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(hf * hf, axis=0) / N + eps)
    tl.store(rstd_ptr + row, rstd)
    y = (hf * rstd).to(y_ptr.dtype.element_ty).to(tl.float32) * w
    tl.store(y_ptr + base, y.to(y_ptr.dtype.element_ty))


@triton.jit
def _neon_add_rmsnorm_bwd_kernel(
    dy_ptr, dh_in_ptr, h_ptr, w_ptr, rstd_ptr, dh_out_ptr, dw_part_ptr, rows, N: tl.constexpr
):
    pid = tl.program_id(0).to(tl.int64)
    grid = tl.num_programs(0).to(tl.int64)
    offs = tl.arange(0, N)
    w = tl.load(w_ptr + offs).to(tl.float32)
    dw_acc = tl.zeros((N,), dtype=tl.float32)
    row = pid
    while row < rows:
        base = row * N + offs
        h = tl.load(h_ptr + base).to(tl.float32)
        dy = tl.load(dy_ptr + base).to(tl.float32)
        dh_in = tl.load(dh_in_ptr + base).to(tl.float32)
        rstd = tl.load(rstd_ptr + row)
        h_norm_lowp = (h * rstd).to(h_ptr.dtype.element_ty).to(tl.float32)
        dw_acc += dy * h_norm_lowp
        m = dy * w
        c = tl.sum(m * h, axis=0) * (rstd * rstd / N)
        dh = rstd * (m - h * c) + dh_in
        tl.store(dh_out_ptr + base, dh.to(dh_out_ptr.dtype.element_ty))
        row += grid
    tl.store(dw_part_ptr + pid * N + offs, dw_acc)


class _NeonTritonAddRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, res: torch.Tensor, w: torch.Tensor, eps: float):
        orig_shape = x.shape
        N = orig_shape[-1]
        x2d = x.reshape(-1, N).contiguous()
        res2d = res.reshape(-1, N).contiguous()
        rows = x2d.shape[0]
        h = torch.empty_like(x2d)
        y = torch.empty_like(x2d)
        rstd = torch.empty((rows,), device=x.device, dtype=torch.float32)
        _neon_add_rmsnorm_fwd_kernel[(rows,)](x2d, res2d, w, h, y, rstd, eps, N=N, num_warps=8)
        ctx.save_for_backward(h, w, rstd)
        ctx.orig_shape = orig_shape
        return h.view(orig_shape), y.view(orig_shape)

    @staticmethod
    def backward(ctx, dh_in: torch.Tensor, dy: torch.Tensor):
        h, w, rstd = ctx.saved_tensors
        rows, N = h.shape
        dy2d = dy.reshape(-1, N).contiguous() if dy is not None else torch.zeros_like(h)
        dh_in2d = dh_in.reshape(-1, N).contiguous() if dh_in is not None else torch.zeros_like(h)
        dh_out = torch.empty_like(h)
        ctas = min(rows, 148)
        dw_part = torch.empty((ctas, N), device=h.device, dtype=torch.float32)
        _neon_add_rmsnorm_bwd_kernel[(ctas,)](
            dy2d, dh_in2d, h, w, rstd, dh_out, dw_part, rows, N=N, num_warps=8
        )
        dw = dw_part.sum(dim=0).to(w.dtype)
        dh_view = dh_out.view(ctx.orig_shape)
        return dh_view, dh_view, dw, None


def patch_mistral4_decoder_layer_add_rmsnorm(model: torch.nn.Module) -> int:
    """Fuse ``hidden_states = residual + hidden_states; hidden_states = self.post_attention_layernorm(hidden_states)``
    in ``Mistral4DecoderLayer.forward`` into a single Triton Residual-Add + RMSNorm kernel."""
    try:
        from transformers.models.mistral4 import modeling_mistral4 as mm4
    except Exception:
        return 0

    patched = 0
    for mod in model.modules():
        if not isinstance(mod, mm4.Mistral4DecoderLayer) or getattr(mod, "_neon_add_norm_patched", False):
            continue
        orig_fwd = mod.forward

        def _make_layer_fwd(orig_fn):
            def _neon_decoder_forward(
                self,
                hidden_states: torch.Tensor,
                attention_mask: torch.Tensor | None = None,
                position_ids: torch.LongTensor | None = None,
                past_key_values=None,
                use_cache: bool | None = False,
                cache_position: torch.LongTensor | None = None,
                position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
                **kwargs,
            ) -> torch.Tensor:
                residual = hidden_states
                hidden_states = self.input_layernorm(hidden_states)
                hidden_states, _ = self.self_attn(
                    hidden_states=hidden_states,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_values=past_key_values,
                    use_cache=use_cache,
                    cache_position=cache_position,
                    position_embeddings=position_embeddings,
                    **kwargs,
                )
                norm = self.post_attention_layernorm
                N = hidden_states.shape[-1]
                if (
                    hidden_states.is_cuda
                    and hidden_states.dtype in (torch.bfloat16, torch.float16)
                    and residual.dtype == hidden_states.dtype
                    and residual.shape == hidden_states.shape
                    and isinstance(norm, mm4.Mistral4RMSNorm)
                    and not norm._forward_pre_hooks
                    and not norm._forward_hooks
                    and norm.weight.dtype == hidden_states.dtype
                    and norm.weight.is_contiguous()
                    and N in (256, 1024, 4096)
                    and (hidden_states.numel() // N) >= 128
                ):
                    residual, hidden_states = _NeonTritonAddRMSNorm.apply(
                        hidden_states, residual, norm.weight, norm.variance_epsilon
                    )
                else:
                    hidden_states = residual + hidden_states
                    residual = hidden_states
                    hidden_states = norm(hidden_states)

                hidden_states = self.mlp(hidden_states)
                hidden_states = residual + hidden_states
                return hidden_states

            return _neon_decoder_forward

        mod.forward = _make_layer_fwd(orig_fwd).__get__(mod, type(mod))
        mod._neon_add_norm_patched = True
        patched += 1
    return patched


def patch_mistral4_rmsnorm(model: torch.nn.Module) -> int:
    """Patch ``Mistral4RMSNorm`` modules with hybrid native F.rms_norm (<=2048 rows) / single-kernel Triton (>2048 rows)."""
    try:
        from transformers.models.mistral4 import modeling_mistral4 as mm4
    except Exception:
        return 0

    patched = 0
    for mod in model.modules():
        if not isinstance(mod, mm4.Mistral4RMSNorm) or getattr(mod, "_neon_rmsnorm_patched", False):
            continue
        orig_fwd = mod.forward

        def _make_norm_fwd(orig_fn):
            def _neon_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
                if (
                    not hidden_states.is_cuda
                    or hidden_states.dtype not in (torch.bfloat16, torch.float16)
                    or self.weight.dtype != hidden_states.dtype
                ):
                    return orig_fn(hidden_states)
                N = hidden_states.shape[-1]
                rows = hidden_states.numel() // N
                if rows > 2048 and N in (256, 1024, 4096) and self.weight.is_contiguous():
                    return _NeonTritonRMSNorm.apply(hidden_states, self.weight, self.variance_epsilon)
                return self.weight * F.rms_norm(
                    hidden_states.float(), (N,), None, self.variance_epsilon
                ).to(hidden_states.dtype)

            return _neon_norm_forward

        mod.forward = _make_norm_fwd(orig_fwd).__get__(mod, type(mod))
        mod._neon_rmsnorm_patched = True
        patched += 1
    return patched


def patch_mistral4_attention(model: torch.nn.Module) -> int:
    """Patch ``Mistral4Attention`` modules in ``model`` with fused Triton MLA RoPE + Llama4 Q-scale + zero-copy FA2."""
    try:
        from transformers.models.mistral4 import modeling_mistral4 as mm4
    except Exception:
        return 0

    patched = 0
    for mod in model.modules():
        if not isinstance(mod, mm4.Mistral4Attention) or getattr(mod, "_neon_mla_patched", False):
            continue
        orig_forward = mod.forward

        def _make_forward(orig_fn):
            def _neon_mla_forward(
                self,
                hidden_states: torch.Tensor,
                position_embeddings: tuple[torch.Tensor, torch.Tensor],
                attention_mask: torch.Tensor | None = None,
                position_ids: torch.Tensor | None = None,
                cache=None,
                **kwargs,
            ):
                if (
                    cache is not None
                    or kwargs.get("past_key_values") is not None
                    or not hidden_states.is_cuda
                    or not getattr(self.config, "rope_interleave", False)
                    or self.qk_nope_head_dim != 64
                    or self.qk_rope_head_dim != 64
                ):
                    return orig_fn(
                        hidden_states,
                        position_embeddings,
                        attention_mask,
                        position_ids,
                        cache=cache,
                        **kwargs,
                    )

                batch_size, seq_length = hidden_states.shape[:-1]
                if self.q_lora_rank is None:
                    q_states = self.q_proj(hidden_states)
                else:
                    q_states = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(hidden_states)))
                q_states = q_states.view(batch_size, seq_length, -1, self.qk_head_dim)
                num_heads = q_states.shape[2]

                compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
                kv_pass, k_rot = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
                kv_pass = self.kv_a_layernorm(kv_pass)

                cos, sin = position_embeddings
                rope_params = self.config.rope_parameters or {}
                beta = rope_params.get("llama_4_scaling_beta")
                orig_max_pos = rope_params.get("original_max_position_embeddings")

                cu_q = kwargs.get("cu_seq_lens_q")
                cu_k = kwargs.get("cu_seq_lens_k")
                max_q = kwargs.get("max_length_q")
                max_k = kwargs.get("max_length_k")
                attn_impl = self.config._attn_implementation
                dropout_p = 0.0 if not self.training else self.attention_dropout
                want_varlen = cu_q is not None and cu_k is not None and max_q is not None and max_k is not None
                want_dense = cu_q is None and cu_k is None and _is_monotonic_pos_ids(position_ids)
                fa_kernel = None
                if (want_varlen or want_dense) and attn_impl in (
                    "flash_attention_2",
                    "flash_attention_3",
                    "flash_attention_4",
                ):
                    if attn_impl == "flash_attention_2":
                        fa_kernel = _flash_attn_varlen_func if want_varlen else _flash_attn_func
                    elif dropout_p == 0.0:
                        try:
                            from halo.models.attention.selection import flash_kernel as _get_flash_kernel

                            fa_kernel = _get_flash_kernel(attn_impl, varlen=want_varlen)
                        except ImportError:
                            fa_kernel = None
                attn_iface_ok = type(mm4.ALL_ATTENTION_FUNCTIONS).__name__ == "AttentionInterface"
                can_direct_fa = (
                    fa_kernel is not None
                    and attention_mask is None
                    and hidden_states.dtype in (torch.bfloat16, torch.float16)
                    and getattr(self, "sliding_window", None) is None
                    and not kwargs.get("output_attentions", False)
                    and attn_iface_ok
                    and self.v_head_dim == 128
                )

                if can_direct_fa:
                    query_states = fused_mla_q_rope_scale_bshd(
                        q_states, cos, sin, position_ids, beta, orig_max_pos,
                        self.qk_nope_head_dim, self.qk_rope_head_dim,
                    )
                    kv_proj_out = self.kv_b_proj(kv_pass)
                    key_states, value_states = fused_mla_kv_rope_expand_bshd(
                        kv_proj_out, k_rot, cos, sin, num_heads,
                        self.qk_nope_head_dim, self.qk_rope_head_dim, self.v_head_dim,
                    )
                    fa_kwargs = {"softmax_scale": self.scaling, "causal": True}
                    if attn_impl == "flash_attention_2":
                        fa_kwargs["dropout_p"] = dropout_p
                    if want_varlen:
                        attn_output = fa_kernel(
                            query_states.reshape(-1, num_heads, self.qk_head_dim),
                            key_states.reshape(-1, num_heads, self.qk_head_dim),
                            value_states.reshape(-1, num_heads, self.v_head_dim),
                            cu_seqlens_q=cu_q,
                            cu_seqlens_k=cu_k,
                            max_seqlen_q=int(max_q),
                            max_seqlen_k=int(max_k),
                            **fa_kwargs,
                        )
                    else:
                        attn_output = fa_kernel(
                            query_states,
                            key_states,
                            value_states,
                            **fa_kwargs,
                        )
                    if isinstance(attn_output, tuple):
                        attn_output = attn_output[0]
                    attn_weights = None
                else:
                    k_pass_4d = kv_pass.view(batch_size, 1, seq_length, self.kv_lora_rank)
                    k_rot_4d = k_rot.view(batch_size, 1, seq_length, self.qk_rope_head_dim)
                    query_states = fused_mla_q_rope_scale(
                        q_states, cos, sin, position_ids, beta, orig_max_pos,
                        self.qk_nope_head_dim, self.qk_rope_head_dim,
                    )
                    k_rot_4d = fused_mla_k_rope(k_rot_4d, cos, sin, self.qk_rope_head_dim)
                    key_states, value_states = self.expand_kv(k_pass_4d, k_rot_4d)
                    attention_interface = mm4.ALL_ATTENTION_FUNCTIONS.get_interface(
                        self.config._attn_implementation, mm4.eager_attention_forward
                    )
                    attn_output, attn_weights = attention_interface(
                        self,
                        query_states,
                        key_states,
                        value_states,
                        attention_mask,
                        dropout=0.0 if not self.training else self.attention_dropout,
                        scaling=self.scaling,
                        position_ids=position_ids,
                        **kwargs,
                    )

                attn_output = attn_output.reshape(batch_size, seq_length, -1).contiguous()
                attn_output = self.o_proj(attn_output)
                return attn_output, attn_weights

            return _neon_mla_forward

        mod.forward = _make_forward(orig_forward).__get__(mod, type(mod))
        mod._neon_mla_patched = True
        patched += 1
    patch_mistral4_rmsnorm(model)
    patch_mistral4_decoder_layer_add_rmsnorm(model)
    return patched
