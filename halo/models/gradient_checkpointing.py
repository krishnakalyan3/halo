"""Recompute scopes shared by an activation checkpoint's two passes, and the gradient-checkpointing enable that
installs them. A scope makes the pass count an exact recompute signal and lets a layer replay first-pass results. Also
the input a reentrant checkpoint needs for its layer's trainable parameters to take a gradient, and the forward
replacement that keeps a transformers layer checkpointing."""

from __future__ import annotations

import functools
import inspect
import logging
import threading
from collections.abc import Callable

import torch
import torch.nn as nn
from torch.utils._pytree import tree_leaves
from transformers.modeling_layers import GradientCheckpointingLayer

logger = logging.getLogger(__name__)

_local = threading.local()


def _stack() -> list[RecomputeScope]:
    """Per thread, as the recompute pass runs on an autograd engine thread."""
    stack = getattr(_local, "stack", None)
    if stack is None:
        stack = _local.stack = []
    return stack


class RecomputeScope:
    """``slot(owner, name)`` hands out that owner's cache dict in call order within the pass: the first pass creates
    slots, the recompute re-reads them positionally. Keyed by checkpoint frame, as a 1F1B pipeline schedule keeps
    several microbatches in flight and the non-reentrant checkpoint runs both passes with grad enabled."""

    __slots__ = ("_slots", "_cursors", "_pass", "grad_enabled")

    def __init__(self):
        self._slots: dict[tuple[int, str], list[dict]] = {}
        self._cursors: dict[tuple[int, str], int] = {}
        self._pass = 0
        # Read before the checkpoint's internal no_grad, so this tells a training microbatch from a no_grad reference
        # or eval forward through the same checkpointed block.
        self.grad_enabled = torch.is_grad_enabled()

    @property
    def is_recompute(self) -> bool:
        return self._pass > 1

    def slot(self, owner: object, name: str) -> dict:
        key = (id(owner), name)
        index = self._cursors.get(key, 0)
        self._cursors[key] = index + 1
        slots = self._slots.setdefault(key, [])
        if index == len(slots):
            if self.is_recompute:
                raise RuntimeError(
                    f"{type(owner).__name__}: checkpoint recompute reached call {index + 1} of "
                    f"'{name}' but the original forward made only {len(slots)} — the recompute took "
                    f"a different path than the forward it must reproduce."
                )
            slots.append({})
        return slots[index]

    def __enter__(self) -> RecomputeScope:
        self._pass += 1
        self._cursors.clear()
        _stack().append(self)
        return self

    def __exit__(self, *exc_info) -> bool:
        _stack().pop()
        # The last pass that reads the slots; the reentrant checkpoint keeps this scope until the loss is dropped, and
        # with it every layer's replay cache, DeepEP receive buffers included.
        if self.is_recompute:
            self._slots.clear()
        return False


def current_graph_task() -> int:
    """``-1`` outside backward."""
    return torch._C._current_graph_task_id()


def in_backward_pass() -> bool:
    """A training forward reaching a layer here is a checkpoint recompute (the signal torch's FSDP2 uses)."""
    return current_graph_task() != -1


def active_recompute_scope() -> RecomputeScope | None:
    stack = _stack()
    return stack[-1] if stack else None


def counts_toward_expert_load() -> bool:
    """Inside a scope, the original pass of a grad-driven invocation; outside one, a grad-enabled pass, as a frozen
    reference forward would skew the balance. The scope's outer grad mode is read, as the reentrant checkpoint runs its
    original forward under ``no_grad``."""
    scope = active_recompute_scope()
    if scope is not None:
        return scope.grad_enabled and not scope.is_recompute
    return torch.is_grad_enabled()


class _LockstepAdaptiveGC:
    """Rank-lockstep, two-tier memory-budgeted selective activation checkpointing.

    Tier 1: Uncheckpoint as many layers as fit using activation-only cost (no 768 MiB saved BF16 expert copy).
    Tier 2: Spend any leftover budget beyond all N layers uncheckpointed to cache BF16 expert copies on early layers
    (avoiding the 0.3 ms/layer backward FP32->BF16 recast).
    """

    def __init__(self, num_layers: int):
        self.num_layers = max(1, num_layers)
        self.cached_shape: tuple[int, int] | None = None
        self.first_seen_idx: int | None = None
        self.num_skip = 0
        self.num_cache_wcast = 0

    def _compute_tiers(self, batch_size: int, seq_len: int) -> tuple[int, int]:
        dev = torch.cuda.current_device()
        os_free, _total = torch.cuda.mem_get_info(dev)
        alloc_free = max(0, torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev))
        usable_free = os_free + alloc_free
        if torch.distributed.is_available() and torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
            t = torch.tensor([usable_free], device=dev, dtype=torch.int64)
            torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MIN)
            usable_free = int(t.item())
        tokens = max(1, batch_size * seq_len)
        # Base 16 GiB reserve + 512 KiB/token for lm_head/CE logits+grads & allocator fragmentation.
        reserve = 16 * (1024**3) + tokens * (512 * 1024)
        budget = usable_free - reserve
        if budget <= 0:
            return 0, 0
        # Tier 1: Activation-only per-layer cost (~16 MiB fixed + 280 KiB/token).
        per_layer_act = 16 * (1024**2) + tokens * (280 * 1024)
        num_skip = min(self.num_layers, int(budget // per_layer_act))
        # Tier 2: Only cache 768 MiB w_cast copies if all layers are already uncheckpointed.
        num_cache_wcast = 0
        if num_skip == self.num_layers:
            leftover = budget - num_skip * per_layer_act
            wcast_bytes = 768 * (1024**2)
            if leftover > wcast_bytes:
                num_cache_wcast = min(self.num_layers, int(leftover // wcast_bytes))
        return num_skip, num_cache_wcast

    def plan_layer(self, layer_idx: int, args: tuple) -> tuple[bool, bool]:
        """Returns ``(skip_gc, cache_wcast)`` for ``layer_idx``."""
        if not torch.is_grad_enabled() or not torch.cuda.is_available():
            return False, True
        from halo.optimizers import neon_adamw

        if not neon_adamw.ADAMW_STATES_ALLOCATED:
            return False, True

        if self.first_seen_idx is None:
            self.first_seen_idx = layer_idx
        rel_idx = layer_idx - self.first_seen_idx
        if rel_idx == 0:
            shape = (1, 2048)
            for a in args:
                if isinstance(a, torch.Tensor) and a.ndim >= 2:
                    shape = (int(a.shape[0]), int(a.shape[1]))
                    break
            changed = 1 if shape != self.cached_shape else 0
            if torch.distributed.is_available() and torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
                flag = torch.tensor([changed, shape[0] * shape[1]], device=torch.cuda.current_device(), dtype=torch.int64)
                torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MAX)
                changed = int(flag[0].item())
                max_tokens = int(flag[1].item())
            else:
                max_tokens = shape[0] * shape[1]
            if changed:
                self.num_skip, self.num_cache_wcast = self._compute_tiers(1, max_tokens)
                self.cached_shape = shape
        skip = 0 <= rel_idx < self.num_skip
        cache_wcast = (0 <= rel_idx < self.num_cache_wcast) if skip else False
        return skip, cache_wcast


def scoped_checkpoint_func(
    inner: Callable, controller: _LockstepAdaptiveGC | None = None, layer_idx: int = 0
) -> Callable:
    """Wrapping the installed function keeps the checkpoint kwargs the model resolved, ``use_reentrant`` above all."""
    if getattr(inner, "_ep_scoped", False):
        return inner

    @functools.wraps(inner)
    def scoped(function: Callable, *args, **kwargs):
        if controller is not None:
            skip, cache_wcast = controller.plan_layer(layer_idx, args)
            if skip:
                from halo.distributed.expert_parallel.moe_layer import compute as ep_compute

                tok = ep_compute._NEON_CACHE_WCAST.set(cache_wcast)
                try:
                    return function(*args, **kwargs)
                finally:
                    ep_compute._NEON_CACHE_WCAST.reset(tok)
        scope = RecomputeScope()

        def in_scope(*call_args, **call_kwargs):
            with scope:
                return function(*call_args, **call_kwargs)

        return inner(in_scope, *args, **kwargs)

    scoped._ep_scoped = True
    return scoped


def install_recompute_scopes(model) -> int:
    """Run after the model's own ``gradient_checkpointing_enable``. Returns the checkpoint functions now scoped,
    already-scoped ones included, so a caller re-enabling GC can tell scopes in place from no checkpoint function."""
    all_targets = [m for m in model.modules() if getattr(m, "_gradient_checkpointing_func", None) is not None]
    target_ids = {id(m) for m in all_targets}
    leaf_targets = [
        m for m in all_targets if not any(id(c) in target_ids and c is not m for c in m.modules())
    ]
    controller = _LockstepAdaptiveGC(len(leaf_targets)) if leaf_targets else None
    leaf_idx = {id(m): idx for idx, m in enumerate(leaf_targets)}
    for module in all_targets:
        if id(module) in leaf_idx:
            module._gradient_checkpointing_func = scoped_checkpoint_func(
                module._gradient_checkpointing_func, controller, layer_idx=leaf_idx[id(module)]
            )
        else:
            module._gradient_checkpointing_func = scoped_checkpoint_func(module._gradient_checkpointing_func)
    return len(all_targets)


def _split_enable_kwargs(
    gradient_checkpointing_kwargs: dict | None, every_n_layers: int = 1, offload: bool = False
) -> tuple[dict | None, int, bool]:
    """Left in the checkpoint kwargs they would reach ``torch.utils.checkpoint`` and fail the first recompute (TRL's
    re-enable passes the args dict unchanged)."""
    kwargs = dict(gradient_checkpointing_kwargs or {})
    every_n_layers = kwargs.pop("every_n_layers", every_n_layers)
    offload = kwargs.pop("offload", offload)
    return kwargs or None, every_n_layers, offload


def _scoped_enable(model: nn.Module, enable: Callable, kwargs_name: str) -> Callable:
    """``enable`` followed by the scope install, taking the checkpoint kwargs first or as ``kwargs_name``."""

    @functools.wraps(enable)
    def enable_with_scopes(checkpointing_kwargs=None, every_n_layers: int = 1, offload: bool = False, **named):
        checkpointing_kwargs = named.pop(kwargs_name, checkpointing_kwargs)
        kwargs, every_n_layers, offload = _split_enable_kwargs(checkpointing_kwargs, every_n_layers, offload)
        result = enable(**{kwargs_name: kwargs}, every_n_layers=every_n_layers, offload=offload, **named)
        install_recompute_scopes(model)
        return result

    enable_with_scopes._ep_scoped = True
    return enable_with_scopes


def _rescope_on_reenable(model: nn.Module) -> None:
    """A re-enable installs HF's bare checkpoint function, and online GRPO re-enables every step. Both spellings are
    wrapped: TRL calls ``gradient_checkpointing_enable``, transformers' Trainer ``activation_checkpointing_enable``."""
    for method, kwargs_name in (
        ("gradient_checkpointing_enable", "gradient_checkpointing_kwargs"),
        ("activation_checkpointing_enable", "activation_checkpointing_kwargs"),
    ):
        enable = getattr(model, method, None)
        if enable is not None and not getattr(enable, "_ep_scoped", False):
            setattr(model, method, _scoped_enable(model, enable, kwargs_name))


def enable_scoped_gradient_checkpointing(model: nn.Module, *, gradient_checkpointing_kwargs: dict) -> None:
    """An EP layer replays its DeepEP dispatch/combine from the scope, as a fresh all-to-all in the recompute would
    invalidate the handle the first pass's backward still holds."""
    if not hasattr(model, "gradient_checkpointing_enable"):
        raise RuntimeError(
            f"gradient_checkpointing=True but {type(model).__name__} has no "
            f"gradient_checkpointing_enable(): the EP path has already disabled HF Trainer's own GC "
            f"setup, so returning here would train with NO gradient checkpointing at the memory "
            f"profile of a run that asked for it. Disable gradient_checkpointing for this model."
        )

    kwargs, every_n_layers, offload = _split_enable_kwargs(gradient_checkpointing_kwargs)
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs=kwargs, every_n_layers=every_n_layers, offload=offload
    )
    scoped = install_recompute_scopes(model)
    if scoped == 0:
        raise RuntimeError(
            f"gradient_checkpointing=True but {type(model).__name__}.gradient_checkpointing_enable() "
            f"installed no checkpoint function: EP's dispatch replay hangs off that function, so the "
            f"run would issue a second DeepEP dispatch inside backward and corrupt every gradient."
        )
    _rescope_on_reenable(model)
    logger.info(
        f"Gradient checkpointing enabled on {scoped} modules (kwargs={kwargs}, every_n_layers={every_n_layers})"
    )


def patch_layer_forward(owner: type, forward: Callable) -> None:
    """Replace ``owner.forward`` with ``forward``. transformers checkpoints a ``GradientCheckpointingLayer`` inside the
    wrapper its ``__init_subclass__`` puts around the class's ``forward``, and only while that wrapper is the class's
    outermost ``forward``. A bare replacement on such a layer therefore runs it unchecked with no error, so the
    replacement is wrapped the same way, and the wrapper it replaces passes through as an inner one."""
    owner.forward = forward
    if issubclass(owner, GradientCheckpointingLayer):
        GradientCheckpointingLayer.__init_subclass__.__func__(owner)


def _declares_non_reentrant(checkpoint_func: Callable) -> bool:
    """Read through :func:`scoped_checkpoint_func` to the ``partial`` transformers installs. A function that declares
    nothing counts as reentrant, as the input it then gets changes no gradient under a non-reentrant one."""
    while (wrapped := getattr(checkpoint_func, "__wrapped__", None)) is not None:
        checkpoint_func = wrapped
    return getattr(checkpoint_func, "keywords", {}).get("use_reentrant") is False


def _with_gradient_carrying_input(layer: GradientCheckpointingLayer, args: tuple, kwargs: dict) -> tuple[tuple, dict]:
    """A reentrant checkpoint's outputs carry a gradient only if a positional input does. transformers' input-grad hook
    gives that to the text embedding and to a tower declaring ``get_input_embeddings``; any other layer behind frozen
    modules, a tower block behind its patch embedding above all, would keep its trainable parameters at no gradient, and
    a frozen one would drop a gradient arriving in another argument. A hidden state passed by keyword moves to the
    positional slot it names, and a detached alias leaves the caller's tensor out of the graph. A layer with nothing
    trainable and no gradient arriving takes no new input."""
    if any(isinstance(arg, torch.Tensor) and arg.requires_grad for arg in args):
        return args, kwargs
    if _declares_non_reentrant(layer._gradient_checkpointing_func):
        return args, kwargs
    if not args:
        first_parameter = next(iter(inspect.signature(layer.forward).parameters), None)
        if isinstance(kwargs.get(first_parameter), torch.Tensor):
            args = (kwargs[first_parameter],)
            kwargs = {name: value for name, value in kwargs.items() if name != first_parameter}
            if args[0].requires_grad:
                return args, kwargs
    arriving = any(isinstance(leaf, torch.Tensor) and leaf.requires_grad for leaf in tree_leaves((args, kwargs)))
    if not arriving and not any(param.requires_grad for param in layer.parameters()):
        return args, kwargs
    for index, arg in enumerate(args):
        if isinstance(arg, torch.Tensor) and arg.is_floating_point():
            return (*args[:index], arg.detach().requires_grad_(), *args[index + 1 :]), kwargs
    raise ValueError(
        f"{type(layer).__name__} trains or takes a gradient under reentrant gradient checkpointing, and takes no "
        f"floating tensor as its first argument or positionally, so its checkpoint's outputs could carry no gradient. "
        f"Pass its hidden state positionally, or train it without gradient checkpointing."
    )


_stock_layer_call = GradientCheckpointingLayer.__call__


@functools.wraps(_stock_layer_call)
def _call_with_gradient_carrying_input(self, *args, **kwargs):
    if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
        args, kwargs = _with_gradient_carrying_input(self, args, kwargs)
    return _stock_layer_call(self, *args, **kwargs)


# At import, as every trainer imports this module and every transformers layer that checkpoints itself runs this call.
GradientCheckpointingLayer.__call__ = _call_with_gradient_carrying_input
