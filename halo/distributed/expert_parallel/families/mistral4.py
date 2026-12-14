"""EP layer for Mistral4 MoE: group-limited routing with a softmax score and no correction bias."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.models.moe.family_specs import MISTRAL4

_FUSED_ROUTER_E = (16, 32, 64, 128)


@triton.jit
def _mistral4_router_fwd_kernel(
    logits_ptr,
    bias_ptr,
    idx_ptr,
    w_ptr,
    scores_ptr,
    scale,
    HAS_BIAS: tl.constexpr,
    NORM_TOPK: tl.constexpr,
    E: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, E)
    x = tl.load(logits_ptr + row * E + offs).to(tl.float32)
    x_max = tl.max(x, axis=0)
    ex = tl.exp(x - x_max)
    s = ex / tl.sum(ex, axis=0)
    tl.store(scores_ptr + row * E + offs, s)

    sel = s + tl.load(bias_ptr + offs).to(tl.float32) if HAS_BIAS else s
    neg_inf = float("-inf")

    i0 = tl.argmax(sel, axis=0)
    sel = tl.where(offs == i0, neg_inf, sel)
    i1 = tl.argmax(sel, axis=0)
    sel = tl.where(offs == i1, neg_inf, sel)
    i2 = tl.argmax(sel, axis=0)
    sel = tl.where(offs == i2, neg_inf, sel)
    i3 = tl.argmax(sel, axis=0)

    w0 = tl.sum(tl.where(offs == i0, s, 0.0), axis=0)
    w1 = tl.sum(tl.where(offs == i1, s, 0.0), axis=0)
    w2 = tl.sum(tl.where(offs == i2, s, 0.0), axis=0)
    w3 = tl.sum(tl.where(offs == i3, s, 0.0), axis=0)

    if NORM_TOPK:
        inv_sum = scale / (w0 + w1 + w2 + w3 + 1e-20)
        w0 = w0 * inv_sum
        w1 = w1 * inv_sum
        w2 = w2 * inv_sum
        w3 = w3 * inv_sum
    else:
        w0 = w0 * scale
        w1 = w1 * scale
        w2 = w2 * scale
        w3 = w3 * scale

    out_base = row * 4
    tl.store(idx_ptr + out_base + 0, i0.to(tl.int64))
    tl.store(idx_ptr + out_base + 1, i1.to(tl.int64))
    tl.store(idx_ptr + out_base + 2, i2.to(tl.int64))
    tl.store(idx_ptr + out_base + 3, i3.to(tl.int64))
    tl.store(w_ptr + out_base + 0, w0)
    tl.store(w_ptr + out_base + 1, w1)
    tl.store(w_ptr + out_base + 2, w2)
    tl.store(w_ptr + out_base + 3, w3)


@triton.jit
def _mistral4_router_bwd_kernel(
    dw_ptr,
    idx_ptr,
    scores_ptr,
    dlogits_ptr,
    scale,
    NORM_TOPK: tl.constexpr,
    E: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, E)
    s = tl.load(scores_ptr + row * E + offs).to(tl.float32)

    in_base = row * 4
    i0 = tl.load(idx_ptr + in_base + 0)
    i1 = tl.load(idx_ptr + in_base + 1)
    i2 = tl.load(idx_ptr + in_base + 2)
    i3 = tl.load(idx_ptr + in_base + 3)
    dw0 = tl.load(dw_ptr + in_base + 0).to(tl.float32) * scale
    dw1 = tl.load(dw_ptr + in_base + 1).to(tl.float32) * scale
    dw2 = tl.load(dw_ptr + in_base + 2).to(tl.float32) * scale
    dw3 = tl.load(dw_ptr + in_base + 3).to(tl.float32) * scale

    if NORM_TOPK:
        g0 = tl.sum(tl.where(offs == i0, s, 0.0), axis=0)
        g1 = tl.sum(tl.where(offs == i1, s, 0.0), axis=0)
        g2 = tl.sum(tl.where(offs == i2, s, 0.0), axis=0)
        g3 = tl.sum(tl.where(offs == i3, s, 0.0), axis=0)
        denom = g0 + g1 + g2 + g3 + 1e-20
        dot = (dw0 * g0 + dw1 * g1 + dw2 * g2 + dw3 * g3) / denom
        ds0 = (dw0 - dot) / denom
        ds1 = (dw1 - dot) / denom
        ds2 = (dw2 - dot) / denom
        ds3 = (dw3 - dot) / denom
    else:
        ds0, ds1, ds2, ds3 = dw0, dw1, dw2, dw3

    ds = tl.where(offs == i0, ds0, 0.0)
    ds = tl.where(offs == i1, ds1, ds)
    ds = tl.where(offs == i2, ds2, ds)
    ds = tl.where(offs == i3, ds3, ds)

    s_dot_ds = tl.sum(s * ds, axis=0)
    dlogits = s * (ds - s_dot_ds)
    tl.store(dlogits_ptr + row * E + offs, dlogits.to(dlogits_ptr.dtype.element_ty))


class _FusedMistral4Router(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits: torch.Tensor, bias: torch.Tensor | None, scale: float, norm_topk: bool):
        tokens, num_experts = logits.shape
        orig_dtype = logits.dtype
        logits_c = logits.contiguous()
        has_bias = bias is not None
        bias_c = bias.contiguous() if has_bias else logits_c
        idx = torch.empty((tokens, 4), device=logits.device, dtype=torch.int64)
        w = torch.empty((tokens, 4), device=logits.device, dtype=torch.float32)
        scores = torch.empty((tokens, num_experts), device=logits.device, dtype=torch.float32)
        _mistral4_router_fwd_kernel[(tokens,)](
            logits_c,
            bias_c,
            idx,
            w,
            scores,
            float(scale),
            HAS_BIAS=has_bias,
            NORM_TOPK=norm_topk,
            E=num_experts,
            num_warps=2 if num_experts <= 32 else 4,
        )
        ctx.save_for_backward(idx, scores)
        ctx.meta = (float(scale), norm_topk, num_experts, orig_dtype)
        return idx, w.to(orig_dtype) if orig_dtype != torch.float32 else w

    @staticmethod
    def backward(ctx, _didx, dw):
        idx, scores = ctx.saved_tensors
        scale, norm_topk, num_experts, orig_dtype = ctx.meta
        tokens = idx.shape[0]
        dlogits = torch.empty((tokens, num_experts), device=scores.device, dtype=orig_dtype)
        _mistral4_router_bwd_kernel[(tokens,)](
            dw.contiguous(),
            idx,
            scores,
            dlogits,
            scale,
            NORM_TOPK=norm_topk,
            E=num_experts,
            num_warps=2 if num_experts <= 32 else 4,
        )
        return dlogits, None, None, None


class EPMistral4MoELayer(EPGroupLimitedMoELayerBase):
    HF_MODULE_NAMES = ("Mistral4MoE",)
    FAMILY = MISTRAL4

    def _routing_scores(self, router_logits: torch.Tensor) -> torch.Tensor:
        """``Mistral4TopkRouter`` scores with a softmax over all experts."""
        return router_logits.softmax(dim=-1)

    def route_tokens_to_experts(self, router_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            router_logits.is_cuda
            and router_logits.ndim == 2
            and router_logits.shape[0] > 0
            and router_logits.shape[1] in _FUSED_ROUTER_E
            and self.top_k == 4
            and self.n_group <= 1
            and self._forced_topk_indices is None
            and self._native_balancing_target() is None
        ):
            bias = self._transient_balancing_bias(router_logits)
            return _FusedMistral4Router.apply(
                router_logits, bias, self.routed_scaling_factor, self.norm_topk_prob
            )
        return super().route_tokens_to_experts(router_logits)
