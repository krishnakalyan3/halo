"""Fused Triton kernels for Mistral-4 MLA:
- Zero-copy [B, S, H, D] interleaved YaRN RoPE + Llama-4 Q-scaling + fused K-RoPE/expand_kv + direct FlashAttention-2.
- Broadcast-safe [B, H, S, D] fallback with fused expand_kv when attention_mask is present or non-FA2 backend is used.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

try:
    from flash_attn import flash_attn_func as _flash_attn_func
except Exception:
    _flash_attn_func = None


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

                can_direct_fa2 = (
                    _flash_attn_func is not None
                    and attention_mask is None
                    and self.config._attn_implementation == "flash_attention_2"
                    and getattr(self, "sliding_window", None) is None
                    and kwargs.get("cu_seq_lens_q") is None
                    and kwargs.get("cu_seq_lens_k") is None
                    and not kwargs.get("output_attentions", False)
                    and self.v_head_dim == 128
                )

                if can_direct_fa2:
                    query_states = fused_mla_q_rope_scale_bshd(
                        q_states, cos, sin, position_ids, beta, orig_max_pos,
                        self.qk_nope_head_dim, self.qk_rope_head_dim,
                    )
                    kv_proj_out = self.kv_b_proj(kv_pass)
                    key_states, value_states = fused_mla_kv_rope_expand_bshd(
                        kv_proj_out, k_rot, cos, sin, num_heads,
                        self.qk_nope_head_dim, self.qk_rope_head_dim, self.v_head_dim,
                    )
                    dropout_p = 0.0 if not self.training else self.attention_dropout
                    attn_output = _flash_attn_func(
                        query_states,
                        key_states,
                        value_states,
                        dropout_p=dropout_p,
                        softmax_scale=self.scaling,
                        causal=True,
                    )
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
    return patched
