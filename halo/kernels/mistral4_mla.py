"""Fused Triton kernels for Mistral-4 MLA interleaved YaRN RoPE + Llama-4 log query scaling + Q/K assembly."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _mla_q_rope_scale_fwd_kernel(
    q_in_ptr,      # [B, S, H, NOPE + 2*HALF_ROPE] contiguous
    cos_ptr,       # [B, S, 2*HALF_ROPE] contiguous (first HALF_ROPE used)
    sin_ptr,       # [B, S, 2*HALF_ROPE] contiguous (first HALF_ROPE used)
    pos_ptr,       # [B, S] contiguous
    q_out_ptr,     # [B, H, S, NOPE + 2*HALF_ROPE] contiguous
    S,
    H,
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
        pos = tl.load(pos_ptr + bs).to(tl.float32)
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

    cs_base = bs * (2 * HALF_ROPE)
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
    dout_ptr,      # [B, H, S, NOPE + 2*HALF_ROPE] contiguous
    cos_ptr,       # [B, S, 2*HALF_ROPE] contiguous
    sin_ptr,       # [B, S, 2*HALF_ROPE] contiguous
    pos_ptr,       # [B, S] contiguous
    dq_in_ptr,     # [B, S, H, NOPE + 2*HALF_ROPE] contiguous
    S,
    H,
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
        pos = tl.load(pos_ptr + bs).to(tl.float32)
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

    cs_base = bs * (2 * HALF_ROPE)
    cos0 = tl.load(cos_ptr + cs_base + offs_h).to(tl.float32)
    sin0 = tl.load(sin_ptr + cs_base + offs_h).to(tl.float32)

    dq_even = do0 * cos0 + do1 * sin0
    dq_odd = -do0 * sin0 + do1 * cos0
    tl.store(dq_in_ptr + in_base + NOPE + 2 * offs_h, dq_even.to(dq_in_ptr.dtype.element_ty))
    tl.store(dq_in_ptr + in_base + NOPE + 2 * offs_h + 1, dq_odd.to(dq_in_ptr.dtype.element_ty))


@triton.jit
def _mla_k_rope_fwd_kernel(
    k_in_ptr,      # [B, 1, S, 2*HALF_ROPE] (or [B, S, 2*HALF_ROPE]) contiguous
    cos_ptr,       # [B, S, 2*HALF_ROPE] contiguous
    sin_ptr,       # [B, S, 2*HALF_ROPE] contiguous
    k_out_ptr,     # [B, 1, S, 2*HALF_ROPE] contiguous
    HALF_ROPE: tl.constexpr,
):
    bs = tl.program_id(0).to(tl.int64)
    base = bs * (2 * HALF_ROPE)
    offs_h = tl.arange(0, HALF_ROPE)
    k_even = tl.load(k_in_ptr + base + 2 * offs_h).to(tl.float32)
    k_odd = tl.load(k_in_ptr + base + 2 * offs_h + 1).to(tl.float32)
    cos0 = tl.load(cos_ptr + base + offs_h).to(tl.float32)
    sin0 = tl.load(sin_ptr + base + offs_h).to(tl.float32)
    out0 = k_even * cos0 - k_odd * sin0
    out1 = k_odd * cos0 + k_even * sin0
    tl.store(k_out_ptr + base + offs_h, out0.to(k_out_ptr.dtype.element_ty))
    tl.store(k_out_ptr + base + HALF_ROPE + offs_h, out1.to(k_out_ptr.dtype.element_ty))


@triton.jit
def _mla_k_rope_bwd_kernel(
    dk_out_ptr,    # [B, 1, S, 2*HALF_ROPE] contiguous
    cos_ptr,       # [B, S, 2*HALF_ROPE] contiguous
    sin_ptr,       # [B, S, 2*HALF_ROPE] contiguous
    dk_in_ptr,     # [B, 1, S, 2*HALF_ROPE] contiguous
    HALF_ROPE: tl.constexpr,
):
    bs = tl.program_id(0).to(tl.int64)
    base = bs * (2 * HALF_ROPE)
    offs_h = tl.arange(0, HALF_ROPE)
    do0 = tl.load(dk_out_ptr + base + offs_h).to(tl.float32)
    do1 = tl.load(dk_out_ptr + base + HALF_ROPE + offs_h).to(tl.float32)
    cos0 = tl.load(cos_ptr + base + offs_h).to(tl.float32)
    sin0 = tl.load(sin_ptr + base + offs_h).to(tl.float32)
    dk_even = do0 * cos0 + do1 * sin0
    dk_odd = -do0 * sin0 + do1 * cos0
    tl.store(dk_in_ptr + base + 2 * offs_h, dk_even.to(dk_in_ptr.dtype.element_ty))
    tl.store(dk_in_ptr + base + 2 * offs_h + 1, dk_odd.to(dk_in_ptr.dtype.element_ty))


class _FusedMLAQRoPEScale(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q_in, cos, sin, pos_ids, beta, orig_max_pos, nope_dim, rope_dim):
        q_in_c = q_in.contiguous()
        cos_c = cos.contiguous()
        sin_c = sin.contiguous()
        has_l4 = beta is not None and orig_max_pos is not None and pos_ids is not None
        pos_c = pos_ids.contiguous() if has_l4 else cos_c
        B, S, H, D = q_in_c.shape
        q_out = torch.empty((B, H, S, D), device=q_in_c.device, dtype=q_in_c.dtype)
        _mla_q_rope_scale_fwd_kernel[(B * S, H)](
            q_in_c,
            cos_c,
            sin_c,
            pos_c,
            q_out,
            S,
            H,
            float(beta) if has_l4 else 0.0,
            float(orig_max_pos) if has_l4 else 1.0,
            HAS_L4_SCALE=has_l4,
            NOPE=nope_dim,
            HALF_ROPE=rope_dim // 2,
            num_warps=2,
        )
        ctx.save_for_backward(cos_c, sin_c, pos_c)
        ctx.has_l4 = has_l4
        ctx.beta = float(beta) if has_l4 else 0.0
        ctx.orig_max_pos = float(orig_max_pos) if has_l4 else 1.0
        ctx.nope_dim = nope_dim
        ctx.rope_dim = rope_dim
        return q_out

    @staticmethod
    def backward(ctx, dout):
        cos_c, sin_c, pos_c = ctx.saved_tensors
        dout_c = dout.contiguous()
        B, H, S, D = dout_c.shape
        dq_in = torch.empty((B, S, H, D), device=dout_c.device, dtype=dout_c.dtype)
        _mla_q_rope_scale_bwd_kernel[(B * S, H)](
            dout_c,
            cos_c,
            sin_c,
            pos_c,
            dq_in,
            S,
            H,
            ctx.beta,
            ctx.orig_max_pos,
            HAS_L4_SCALE=ctx.has_l4,
            NOPE=ctx.nope_dim,
            HALF_ROPE=ctx.rope_dim // 2,
            num_warps=2,
        )
        return dq_in, None, None, None, None, None, None, None


class _FusedMLAKRoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, k_rot, cos, sin, rope_dim):
        k_c = k_rot.contiguous()
        cos_c = cos.contiguous()
        sin_c = sin.contiguous()
        B, _, S, _ = k_c.shape
        k_out = torch.empty_like(k_c)
        _mla_k_rope_fwd_kernel[(B * S,)](
            k_c, cos_c, sin_c, k_out, HALF_ROPE=rope_dim // 2, num_warps=2
        )
        ctx.save_for_backward(cos_c, sin_c)
        ctx.rope_dim = rope_dim
        return k_out

    @staticmethod
    def backward(ctx, dk_out):
        cos_c, sin_c = ctx.saved_tensors
        dk_c = dk_out.contiguous()
        B, _, S, _ = dk_c.shape
        dk_in = torch.empty_like(dk_c)
        _mla_k_rope_bwd_kernel[(B * S,)](
            dk_c, cos_c, sin_c, dk_in, HALF_ROPE=ctx.rope_dim // 2, num_warps=2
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
    """Fused transpose + interleaved YaRN RoPE + cat + Llama4 log query scaling on ``[B, S, H, D] -> [B, H, S, D]``."""
    return _FusedMLAQRoPEScale.apply(q_states, cos, sin, position_ids, beta, orig_max_pos, nope_dim, rope_dim)


def fused_mla_k_rope(
    k_rot: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rope_dim: int
) -> torch.Tensor:
    """Fused interleaved YaRN RoPE on single-head ``k_rot`` ``[B, 1, S, D_rope]``."""
    return _FusedMLAKRoPE.apply(k_rot, cos, sin, rope_dim)


def patch_mistral4_attention(model: torch.nn.Module) -> int:
    """Patch ``Mistral4Attention`` modules in ``model`` to use fused Triton interleaved YaRN RoPE + Llama4 Q-scale."""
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

                compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
                kv_pass, k_rot = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
                k_pass = self.kv_a_layernorm(kv_pass).view(batch_size, 1, seq_length, self.kv_lora_rank)
                k_rot = k_rot.view(batch_size, 1, seq_length, self.qk_rope_head_dim)

                cos, sin = position_embeddings
                rope_params = self.config.rope_parameters or {}
                beta = rope_params.get("llama_4_scaling_beta")
                orig_max_pos = rope_params.get("original_max_position_embeddings")

                query_states = fused_mla_q_rope_scale(
                    q_states, cos, sin, position_ids, beta, orig_max_pos, self.qk_nope_head_dim, self.qk_rope_head_dim
                )
                k_rot = fused_mla_k_rope(k_rot, cos, sin, self.qk_rope_head_dim)

                key_states, value_states = self.expand_kv(k_pass, k_rot)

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
