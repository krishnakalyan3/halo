"""Bandwidth-saturated Triton FP32 AdamW with deferred gradient clipping and fast L2 grad-norm."""

from __future__ import annotations

import math
from typing import Any

import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.distributed.tensor import DTensor
from torch.optim import Optimizer

_LARGE_TENSOR_NUMEL = 1_048_576
_INT32_MAX = 2_147_483_647
_ADAMW_BLOCK = 1024
_NORM_BLOCK = 1024


@triton.jit(do_not_specialize=["n_elements", "beta1", "beta2", "eps", "wd_factor", "step_size", "inv_sqrt_bc2"])
def _neon_adamw_fp32_kernel(
    p_ptr,
    g_ptr,
    m_ptr,
    v_ptr,
    scale_ptr,
    n_elements,
    beta1,
    beta2,
    eps,
    wd_factor,
    step_size,
    inv_sqrt_bc2,
    HAS_SCALE: tl.constexpr,
    HAS_WD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements

    g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if HAS_SCALE:
        scale = tl.load(scale_ptr).to(tl.float32)
        g = g * scale

    m = tl.load(m_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    m = beta1 * m + (1.0 - beta1) * g
    tl.store(m_ptr + offs, m, mask=mask)

    v = tl.load(v_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    v = beta2 * v + (1.0 - beta2) * (g * g)
    tl.store(v_ptr + offs, v, mask=mask)

    p = tl.load(p_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if HAS_WD:
        p = p * wd_factor
    denom = tl.sqrt(v) * inv_sqrt_bc2 + eps
    p = p - step_size * (m / denom)
    tl.store(p_ptr + offs, p, mask=mask)


@triton.jit(do_not_specialize=["n_elements"])
def _neon_l2_norm_sq_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    BLOCK: tl.constexpr,
    STRIDE_BLOCKS: tl.constexpr,
):
    pid = tl.program_id(0)
    grid = tl.num_programs(0)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    step = grid * BLOCK
    for _ in range(STRIDE_BLOCKS):
        mask = offs < n_elements
        val = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        acc += val * val
        offs += step
    tl.store(out_ptr + pid, tl.sum(acc, axis=0))


def fast_local_grad_norm_sq(shards: list[Tensor], *, device: torch.device) -> Tensor:
    """Streaming Triton squared-L2 norm over large contiguous CUDA shards + foreach fallback for small shards."""
    if not shards:
        return torch.zeros((), device=device, dtype=torch.float32)

    large: list[Tensor] = []
    small: list[Tensor] = []
    for s in shards:
        if s.is_cuda and s.is_contiguous() and _LARGE_TENSOR_NUMEL <= s.numel() <= _INT32_MAX:
            large.append(s)
        else:
            small.append(s)

    total_sq = torch.zeros((), device=device, dtype=torch.float32)
    if small:
        norms = torch._foreach_norm(small, dtype=torch.float32)
        total_sq = total_sq + torch.linalg.vector_norm(torch.stack(norms)).pow(2).to(device)

    if large:
        num_ctas = 1024
        partials = torch.empty((len(large), num_ctas), device=device, dtype=torch.float32)
        for idx, tensor in enumerate(large):
            n = tensor.numel()
            total_blocks = triton.cdiv(n, _NORM_BLOCK)
            grid = min(num_ctas, total_blocks)
            stride_blocks = triton.cdiv(total_blocks, grid)
            if grid < num_ctas:
                partials[idx, grid:].zero_()
            _neon_l2_norm_sq_kernel[(grid,)](
                tensor,
                partials[idx],
                n,
                BLOCK=_NORM_BLOCK,
                STRIDE_BLOCKS=stride_blocks,
                num_warps=4,
            )
        total_sq = total_sq + partials.sum()

    return total_sq


class NeonFusedAdamW(Optimizer):
    """Drop-in FP32 AdamW exposing ``defer_grad_scale`` and streaming Triton kernels for large tensors."""

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        **kwargs: Any,
    ) -> None:
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)
        self._grad_scale: Tensor | None = None

    def defer_grad_scale(self, scale: Tensor) -> None:
        self._grad_scale = scale.detach().to(dtype=torch.float32).reshape(())

    def zero_grad(self, set_to_none: bool = True) -> None:
        self._grad_scale = None
        super().zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        grad_scale = self._grad_scale
        self._grad_scale = None

        for group in self.param_groups:
            lr = float(group["lr"])
            beta1, beta2 = group["betas"]
            eps = float(group["eps"])
            wd = float(group["weight_decay"])

            small_params: list[Tensor] = []
            small_grads: list[Tensor] = []
            small_exp_avgs: list[Tensor] = []
            small_exp_avg_sqs: list[Tensor] = []
            small_steps: list[Tensor] = []

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                p_local = p.to_local() if isinstance(p, DTensor) else p
                g_local = grad.to_local() if isinstance(grad, DTensor) else grad
                n = p_local.numel()
                if n == 0:
                    continue

                state = self.state[p]
                if len(state) == 0:
                    state["step"] = torch.zeros((), dtype=torch.float32, device=p_local.device)
                    state["exp_avg"] = torch.zeros_like(p_local, memory_format=torch.preserve_format)
                    state["exp_avg_sq"] = torch.zeros_like(p_local, memory_format=torch.preserve_format)

                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]

                if (
                    p_local.is_cuda
                    and p_local.dtype == torch.float32
                    and p_local.is_contiguous()
                    and g_local.is_contiguous()
                    and exp_avg.is_contiguous()
                    and exp_avg_sq.is_contiguous()
                    and _LARGE_TENSOR_NUMEL <= n <= _INT32_MAX
                ):
                    step_int = state.get("_step_int", 0) + 1
                    state["_step_int"] = step_int
                    bc1 = 1.0 - beta1**step_int
                    bc2 = 1.0 - beta2**step_int
                    step_size = lr / bc1
                    inv_sqrt_bc2 = 1.0 / math.sqrt(bc2)
                    wd_factor = 1.0 - lr * wd
                    grid = (triton.cdiv(n, _ADAMW_BLOCK),)
                    scale_arg = grad_scale if grad_scale is not None else p_local
                    _neon_adamw_fp32_kernel[grid](
                        p_local,
                        g_local,
                        exp_avg,
                        exp_avg_sq,
                        scale_arg,
                        n,
                        beta1,
                        beta2,
                        eps,
                        wd_factor,
                        step_size,
                        inv_sqrt_bc2,
                        HAS_SCALE=grad_scale is not None,
                        HAS_WD=(wd != 0.0),
                        BLOCK=_ADAMW_BLOCK,
                        num_warps=8,
                    )
                else:
                    small_params.append(p_local)
                    small_grads.append(g_local)
                    small_exp_avgs.append(exp_avg)
                    small_exp_avg_sqs.append(exp_avg_sq)
                    small_steps.append(state["step"])

            if small_params:
                if grad_scale is not None:
                    torch._foreach_mul_(small_grads, grad_scale)
                by_dtype: dict[torch.dtype, list[int]] = {}
                for i, sp in enumerate(small_params):
                    by_dtype.setdefault(sp.dtype, []).append(i)
                for idxs in by_dtype.values():
                    ps = [small_params[i] for i in idxs]
                    gs = [small_grads[i] for i in idxs]
                    ms = [small_exp_avgs[i] for i in idxs]
                    vs = [small_exp_avg_sqs[i] for i in idxs]
                    ss = [small_steps[i] for i in idxs]
                    torch._fused_adamw_(
                        ps,
                        gs,
                        ms,
                        vs,
                        [],
                        ss,
                        amsgrad=False,
                        lr=lr,
                        beta1=beta1,
                        beta2=beta2,
                        weight_decay=wd,
                        eps=eps,
                        maximize=False,
                        grad_scale=None,
                        found_inf=None,
                    )

        return loss
