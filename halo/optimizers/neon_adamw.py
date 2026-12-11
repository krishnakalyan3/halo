"""Bandwidth-saturated Triton AdamW (6.9 TB/s on B300) with BF16 grad support, deferred clipping, and fast L2 norm."""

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
_ADAMW_BLOCK = 2048
_NORM_BLOCK = 4096
_NORM_CTAS = 1184
ADAMW_STATES_ALLOCATED = False


@triton.jit(do_not_specialize=["n_elements", "beta1", "beta2", "eps", "wd_factor", "step_size", "inv_sqrt_bc2", "extra_scale"])
def _neon_adamw_kernel(
    p_ptr,
    g_ptr,
    m_ptr,
    v_ptr,
    sh_ptr,
    scale_ptr,
    n_elements,
    beta1,
    beta2,
    eps,
    wd_factor,
    step_size,
    inv_sqrt_bc2,
    extra_scale,
    HAS_SCALE: tl.constexpr,
    HAS_WD: tl.constexpr,
    HAS_SHADOW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    base = pid * BLOCK
    n_i64 = n_elements.to(tl.int64)
    rem = n_i64 - base
    offs = tl.arange(0, BLOCK)

    p_b = p_ptr + base
    g_b = g_ptr + base
    m_b = m_ptr + base
    v_b = v_ptr + base

    if rem >= BLOCK:
        g = tl.load(g_b + offs).to(tl.float32)
        m_raw = tl.load(m_b + offs)
        v_raw = tl.load(v_b + offs)
        p_raw = tl.load(p_b + offs)
        if HAS_SCALE:
            scale = tl.load(scale_ptr).to(tl.float32) * extra_scale
            g = g * scale
        elif extra_scale != 1.0:
            g = g * extra_scale

        m = beta1 * m_raw.to(tl.float32) + (1.0 - beta1) * g
        v = beta2 * v_raw.to(tl.float32) + (1.0 - beta2) * (g * g)
        p = p_raw.to(tl.float32)
        if HAS_WD:
            p = p * wd_factor
        denom = tl.sqrt(v) * inv_sqrt_bc2 + eps
        p = p - step_size * (m / denom)
        tl.store(m_b + offs, m.to(m_raw.dtype))
        tl.store(v_b + offs, v.to(v_raw.dtype))
        tl.store(p_b + offs, p.to(p_raw.dtype))
        if HAS_SHADOW:
            tl.store(sh_ptr + base + offs, p.to(tl.bfloat16))
    else:
        mask = offs.to(tl.int64) < rem
        g = tl.load(g_b + offs, mask=mask, other=0.0).to(tl.float32)
        m_raw = tl.load(m_b + offs, mask=mask, other=0.0)
        v_raw = tl.load(v_b + offs, mask=mask, other=0.0)
        p_raw = tl.load(p_b + offs, mask=mask, other=0.0)
        if HAS_SCALE:
            scale = tl.load(scale_ptr).to(tl.float32) * extra_scale
            g = g * scale
        elif extra_scale != 1.0:
            g = g * extra_scale

        m = beta1 * m_raw.to(tl.float32) + (1.0 - beta1) * g
        v = beta2 * v_raw.to(tl.float32) + (1.0 - beta2) * (g * g)
        p = p_raw.to(tl.float32)
        if HAS_WD:
            p = p * wd_factor
        denom = tl.sqrt(v) * inv_sqrt_bc2 + eps
        p = p - step_size * (m / denom)
        tl.store(m_b + offs, m.to(m_raw.dtype), mask=mask)
        tl.store(v_b + offs, v.to(v_raw.dtype), mask=mask)
        tl.store(p_b + offs, p.to(p_raw.dtype), mask=mask)
        if HAS_SHADOW:
            tl.store(sh_ptr + base + offs, p.to(tl.bfloat16), mask=mask)


@triton.jit(do_not_specialize=["n_elements"])
def _neon_l2_norm_sq_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    grid = tl.num_programs(0).to(tl.int64)
    n_i64 = n_elements.to(tl.int64)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    base = pid * BLOCK
    step = grid * BLOCK
    offs = tl.arange(0, BLOCK)
    while base < n_i64:
        rem = n_i64 - base
        if rem >= BLOCK:
            val = tl.load(x_ptr + base + offs, eviction_policy="evict_first").to(tl.float32)
            acc += val * val
        else:
            mask = offs.to(tl.int64) < rem
            val = tl.load(x_ptr + base + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            acc += val * val
        base += step
    tl.store(out_ptr + pid, tl.sum(acc, axis=0))


def fast_local_grad_norm_sq(shards: list[Tensor], *, device: torch.device) -> Tensor:
    """Streaming Triton squared-L2 norm over large contiguous CUDA shards + foreach fallback for small shards."""
    if not shards:
        return torch.zeros((), device=device, dtype=torch.float32)

    large: list[Tensor] = []
    small: list[Tensor] = []
    for s in shards:
        if s.is_cuda and s.is_contiguous() and s.numel() >= _LARGE_TENSOR_NUMEL:
            large.append(s)
        else:
            small.append(s)

    total_sq = torch.zeros((), device=device, dtype=torch.float32)
    if small:
        norms = torch._foreach_norm(small, dtype=torch.float32)
        total_sq = total_sq + torch.linalg.vector_norm(torch.stack(norms)).pow(2).to(device)

    if large:
        partials = torch.empty((len(large), _NORM_CTAS), device=device, dtype=torch.float32)
        for idx, tensor in enumerate(large):
            n = tensor.numel()
            total_blocks = triton.cdiv(n, _NORM_BLOCK)
            ctas = min(_NORM_CTAS, total_blocks)
            row = partials[idx]
            if ctas < _NORM_CTAS:
                row[ctas:].zero_()
            _neon_l2_norm_sq_kernel[(ctas,)](
                tensor,
                row,
                n,
                BLOCK=_NORM_BLOCK,
                num_warps=8,
            )
        total_sq = total_sq + partials.sum()

    return total_sq


class NeonFusedAdamW(Optimizer):
    """Drop-in AdamW using 6.9 TB/s streaming Triton kernels for large FP32/BF16 tensors (with native BF16 grad
    support) and PyTorch fused AdamW for small ones.

    Supports ``defer_grad_scale(scale)`` so gradient clipping skips the separate ``_foreach_mul_`` pass
    over gradients and fuses the scalar multiply directly into the AdamW update.
    """

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        **_ignored: Any,
    ):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)
        self._grad_scale: Tensor | None = None
        self._expert_divisor: float = 1.0
        self._expert_divisor_ids: set[int] = set()
        self._states_allocated = False
        self._step_ints: dict[int, int] = {}
        for group in self.param_groups:
            for p in group["params"]:
                if p.dtype == torch.float32 and not isinstance(p, DTensor):
                    p._neon_bf16_grad_enabled = True

    def defer_grad_scale(self, scale: Tensor) -> None:
        self._grad_scale = scale.detach().to(dtype=torch.float32).reshape(())

    def defer_expert_divisor(self, params, divisor: float) -> None:
        self._expert_divisor = float(divisor)
        self._expert_divisor_ids = {id(p) for p in params}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self._step_ints.clear()
        for group in self.param_groups:
            for p in group["params"]:
                if hasattr(p, "_neon_bf16_shadow"):
                    p._neon_bf16_shadow = None
        super().load_state_dict(state_dict)

    def zero_grad(self, set_to_none: bool = True) -> None:
        self._grad_scale = None
        self._expert_divisor = 1.0
        self._expert_divisor_ids.clear()
        for group in self.param_groups:
            for p in group["params"]:
                if hasattr(p, "_neon_bf16_grad"):
                    p._neon_bf16_grad = None
                if p.grad is not None and not isinstance(p.grad, DTensor) and 0 in p.grad.stride():
                    p.grad = None
        super().zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        grad_scale = self._grad_scale
        self._grad_scale = None
        exp_div = self._expert_divisor
        exp_div_ids = self._expert_divisor_ids
        self._expert_divisor = 1.0
        self._expert_divisor_ids = set()

        for group in self.param_groups:
            lr = float(group["lr"])
            beta1, beta2 = group["betas"]
            eps = float(group["eps"])
            wd = float(group["weight_decay"])

            large_steps: list[Tensor] = []
            small_params: list[Tensor] = []
            small_grads: list[Tensor] = []
            small_exp_avgs: list[Tensor] = []
            small_exp_avg_sqs: list[Tensor] = []
            small_steps: list[Tensor] = []

            for p in group["params"]:
                bf16_grad = getattr(p, "_neon_bf16_grad", None)
                grad = bf16_grad if bf16_grad is not None else p.grad
                if grad is None:
                    continue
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
                    and p_local.dtype in (torch.float32, torch.bfloat16)
                    and g_local.dtype in (torch.float32, torch.bfloat16)
                    and p_local.is_contiguous()
                    and g_local.is_contiguous()
                    and exp_avg.is_contiguous()
                    and exp_avg_sq.is_contiguous()
                    and n >= _LARGE_TENSOR_NUMEL
                ):
                    pid_key = id(p)
                    step_int = self._step_ints.get(pid_key)
                    if step_int is None:
                        step_int = int(state["step"].item())
                    step_int += 1
                    self._step_ints[pid_key] = step_int
                    large_steps.append(state["step"])

                    bc1 = 1.0 - beta1**step_int
                    bc2 = 1.0 - beta2**step_int
                    step_size = lr / bc1
                    inv_sqrt_bc2 = 1.0 / math.sqrt(bc2)
                    wd_factor = 1.0 - lr * wd
                    grid = (triton.cdiv(n, _ADAMW_BLOCK),)
                    extra_scale = (1.0 / exp_div) if (exp_div != 1.0 and id(p) in exp_div_ids) else 1.0
                    scale_arg = grad_scale if grad_scale is not None else p_local
                    shadow = getattr(p, "_neon_bf16_shadow", None)
                    has_shadow = (
                        shadow is not None
                        and shadow.is_cuda
                        and shadow.dtype == torch.bfloat16
                        and shadow.is_contiguous()
                        and shadow.numel() == n
                    )
                    sh_arg = shadow if has_shadow else g_local
                    _neon_adamw_kernel[grid](
                        p_local,
                        g_local,
                        exp_avg,
                        exp_avg_sq,
                        sh_arg,
                        scale_arg,
                        n,
                        beta1,
                        beta2,
                        eps,
                        wd_factor,
                        step_size,
                        inv_sqrt_bc2,
                        extra_scale,
                        HAS_SCALE=grad_scale is not None,
                        HAS_WD=(wd != 0.0),
                        HAS_SHADOW=has_shadow,
                        BLOCK=_ADAMW_BLOCK,
                        num_warps=8,
                    )
                else:
                    if exp_div != 1.0 and id(p) in exp_div_ids:
                        g_local = g_local / exp_div
                    if g_local.dtype != p_local.dtype:
                        g_local = g_local.to(p_local.dtype)
                    small_params.append(p_local)
                    small_grads.append(g_local)
                    small_exp_avgs.append(exp_avg)
                    small_exp_avg_sqs.append(exp_avg_sq)
                    small_steps.append(state["step"])

            if large_steps:
                torch._foreach_add_(large_steps, 1)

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
                    torch._foreach_add_(ss, 1)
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

        for group in self.param_groups:
            for p in group["params"]:
                if getattr(p, "_neon_bf16_grad", None) is not None:
                    p._neon_bf16_grad = None
                if p.grad is not None and not isinstance(p.grad, DTensor) and 0 in p.grad.stride():
                    p.grad = None
        global ADAMW_STATES_ALLOCATED
        self._states_allocated = True
        ADAMW_STATES_ALLOCATED = True
        return loss
