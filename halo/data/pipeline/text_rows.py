"""Text row processors: the per-row chat render and tokenization a coordinated map runs over a text corpus."""

import functools
from collections.abc import Callable
from typing import Any

import numpy as np
import pyarrow as pa
from tokenizers import Tokenizer
from transformers import PreTrainedTokenizer, TokenizersBackend

from halo.data.chat_render import (
    render_chat_template,
    render_conversation,
    tokenize_rendered,
    tokenize_training_conversation,
    warn_if_reply_misses_generation_prompt,
)
from halo.data.conversation import (
    TEMPLATE_COLUMN_KNOBS,
    chat_template_kwargs,
    reject_image_content,
    resolve_json_value,
)
from halo.data.pipeline.rejected_rows import build_rejection_row
from halo.data.token_alignment import ALIGNED_ROW_COLUMNS, tokenize_aligned_training_conversation
from halo.models.introspection.context_window import is_bounded_length

_TEXT_RENDER_KNOBS = (
    "conversation_field",
    "system_prompt",
    "model_supports_system_role",
    "interleaved_thinking",
    *TEMPLATE_COLUMN_KNOBS,
)


def text_render_kwargs(args) -> dict[str, Any]:
    """One dict for a text renderer and its map-cache key, so the key cannot miss a knob the render reads."""
    return {name: getattr(args, name) for name in _TEXT_RENDER_KNOBS}


def render_row_conversation(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
) -> str:
    """``add_generation_prompt`` drops the final message: on the generation-eval path the trailing assistant turn is
    the reference answer to regenerate."""
    conversation = resolve_json_value(row[conversation_field])
    if add_generation_prompt:
        conversation = conversation[:-1]

    return render_conversation(
        tokenizer,
        conversation,
        row,
        conversation_field=conversation_field,
        system_prompt=system_prompt,
        model_supports_system_role=model_supports_system_role,
        add_generation_prompt=add_generation_prompt,
        interleaved_thinking=interleaved_thinking,
        tools_field=tools_field,
        reasoning_effort_field=reasoning_effort_field,
    )


def tokenize_training_row(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    eos_token_ids: frozenset[int],
    *,
    conversation_field: str,
    **render_kwargs,
):
    """One row's whole conversation as an untruncated training row (:func:`tokenize_training_conversation`)."""
    encoded, _ = tokenize_training_conversation(
        tokenizer,
        resolve_json_value(row[conversation_field]),
        row,
        eos_token_ids,
        conversation_field=conversation_field,
        **render_kwargs,
    )
    return encoded


def tokenize_aligned_training_row(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    teacher_tokenizer: PreTrainedTokenizer,
    eos_token_ids: frozenset[int],
    *,
    conversation_field: str,
    **render_kwargs,
) -> dict[str, list[int] | np.ndarray]:
    """:func:`tokenize_training_row` plus the teacher's tokens of the same text and the groups aligning the two
    (:func:`~halo.data.token_alignment.tokenize_aligned_training_conversation`), as int32 arrays: ``datasets`` stores
    ``input_ids`` as int32 by its name alone and would store these as int64."""
    tokenized = tokenize_aligned_training_conversation(
        tokenizer,
        teacher_tokenizer,
        resolve_json_value(row[conversation_field]),
        row,
        eos_token_ids,
        conversation_field=conversation_field,
        **render_kwargs,
    )
    return tokenized | {name: np.asarray(tokenized[name], dtype=np.int32) for name in ALIGNED_ROW_COLUMNS}


def prepare_generative_row(row, tokenizer, max_length, tools_field=None, reasoning_effort_field=None):
    """``row["prompt"]`` messages to a tokenized, padded generation prompt, capped at a bounded ``max_length``."""
    reject_image_content(row["prompt"], "prompt field 'prompt'")
    constructed_prompt = render_chat_template(
        tokenizer,
        row["prompt"],
        add_generation_prompt=True,
        **chat_template_kwargs(
            row, interleaved_thinking=False, tools_field=tools_field, reasoning_effort_field=reasoning_effort_field
        ),
    )
    # An unset cap means no cap: HF resolves `truncation=True, max_length=None` to the model_max_length.
    return tokenize_rendered(
        tokenizer,
        constructed_prompt,
        for_generation=True,
        truncation=is_bounded_length(max_length),
        padding=True,
        max_length=max_length,
    )


def build_chat_row_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
    *,
    eos_token_ids: frozenset[int],
    teacher_tokenizer: PreTrainedTokenizer | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """A row map that chat-templates and tokenizes; a row over ``max_length`` becomes the typed rejection row.
    ``eos_token_ids`` are the model's terminators, which decide whether a training row's last turn is closed. A
    ``teacher_tokenizer`` adds the teacher's tokens of each training row and their alignment
    (:func:`tokenize_aligned_training_row`), the row dropped when either side is over ``max_length``."""
    if not add_generation_prompt:
        warn_if_reply_misses_generation_prompt(tokenizer)
    none_example = build_rejection_row(tokenizer, truncation=True, padding=False, max_length=max_length)
    if teacher_tokenizer is not None:
        none_example.update({name: np.zeros(1, dtype=np.int32) for name in ALIGNED_ROW_COLUMNS})
    knobs = {
        "conversation_field": conversation_field,
        "system_prompt": system_prompt,
        "model_supports_system_role": model_supports_system_role,
        "interleaved_thinking": interleaved_thinking,
        "tools_field": tools_field,
        "reasoning_effort_field": reasoning_effort_field,
    }
    # Partials: the map's cache key reads a partial's bound arguments and skips a dict a closure captures.
    render_prompt = functools.partial(
        render_row_conversation, tokenizer=tokenizer, add_generation_prompt=True, **knobs
    )
    if teacher_tokenizer is None:
        tokenize_row = functools.partial(
            tokenize_training_row, tokenizer=tokenizer, eos_token_ids=eos_token_ids, **knobs
        )
    else:
        tokenize_row = functools.partial(
            tokenize_aligned_training_row,
            tokenizer=tokenizer,
            teacher_tokenizer=teacher_tokenizer,
            eos_token_ids=eos_token_ids,
            **knobs,
        )

    def process_row(row: dict[str, Any]) -> dict[str, Any]:
        if add_generation_prompt:
            # Generation prompts must not end with a tokenizer-appended turn terminator (Zaya-style).
            tokenized = tokenize_rendered(
                tokenizer, render_prompt(row), for_generation=True, truncation=False, padding=False
            )
        else:
            tokenized = tokenize_row(row)
        if max(len(tokenized["input_ids"]), len(tokenized.get("teacher_input_ids", ()))) > max_length:
            return none_example.copy()
        return tokenized

    return process_row


def _raw_batch_ids(tokenizer: PreTrainedTokenizer, documents: list[str]) -> list[list[int]]:
    # A plain-text row consumes only IDs. Leave any backend state transitions to the HF wrapper.
    if type(tokenizer) is TokenizersBackend and not hasattr(tokenizer, "_switch_to_input_mode"):
        backend = tokenizer.backend_tokenizer
        if (
            type(backend) is Tokenizer
            and backend.truncation is None
            and backend.padding is None
            and backend.encode_special_tokens == tokenizer.split_special_tokens
        ):
            encoded = backend.encode_batch_fast(documents, add_special_tokens=False)
            rows = [encoding.ids for encoding in encoded]
            for ids in rows:
                tokenizer._eventual_warn_about_too_long_sequence(ids, max_length=None, verbose=True)
            return rows
    return tokenizer(documents, add_special_tokens=False, truncation=False)["input_ids"]


def _finish_text_ids(ids: list[int], cap: int | None, eos_id: int | None) -> list[int]:
    if cap is not None and len(ids) > cap:
        ids = ids[:cap]
    if eos_id is not None:
        ids = ids + [eos_id]
    return ids


def _raw_text_table(rows: list[list[int]], valid: list[int]) -> pa.Table | None:
    """Write the usual HF token widths and reuse the ID offsets for the binary attention mask."""
    try:
        tokens = pa.array(rows, type=pa.list_(pa.int32()))
    except (OverflowError, pa.ArrowInvalid, pa.ArrowCapacityError):
        return None  # Let the ordinary writer infer wide IDs or report its casting error.
    mask = np.ones(len(tokens.values), dtype=np.int8)
    if len(valid) != len(rows):
        rejected = np.ones(len(rows), dtype=bool)
        rejected[valid] = False
        # Each rejection sentinel has exactly one token and one zero mask element.
        mask[tokens.offsets.to_numpy()[:-1][rejected]] = 0
    return pa.table({"input_ids": tokens, "attention_mask": pa.ListArray.from_arrays(tokens.offsets, pa.array(mask))})


def build_text_row_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    text_field: str = "text",
    append_eos: bool = True,
    truncate: bool = True,
    *,
    batched: bool = False,
    arrow_batch: bool = False,
) -> Callable[[dict[str, Any]], dict[str, Any] | pa.Table]:
    """Row map for raw-text (pretraining) documents: a trailing EOS per document so packing keeps boundaries, the typed
    rejection row for empty text. ``truncate=False`` when packing leaves the overflow to the strategy (``bfd_split``
    keeps it, ``bfd`` drops it)."""
    eos_id = tokenizer.eos_token_id if append_eos else None
    # With no EOS, an entire batch can tokenize to empty lists. Preserve HF's null inference in that case.
    use_arrow = (
        arrow_batch
        and eos_id is not None
        and type(tokenizer) is TokenizersBackend
        and type(tokenizer.backend_tokenizer) is Tokenizer
        and not hasattr(tokenizer, "_switch_to_input_mode")
    )
    # Reserve the final slot before appending EOS, including for documents at or above the cap.
    cap = max_length - int(eos_id is not None) if truncate else None

    def process_row(row: dict[str, Any]) -> dict[str, Any]:
        text = row.get(text_field)
        if not isinstance(text, str) or not text:
            return build_rejection_row()
        ids = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
        ids = _finish_text_ids(ids, cap, eos_id)
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    def process_batch(batch: dict[str, Any]) -> dict[str, Any] | pa.Table:
        texts = batch[text_field]
        positions = [i for i, text in enumerate(texts) if isinstance(text, str) and text]
        # Typed sentinels keep even an all-rejected writer batch compatible with later valid rows.
        rejection = build_rejection_row()
        rows = [rejection["input_ids"]] * len(texts)
        if positions:
            documents = [texts[i] for i in positions]
            encoded = _raw_batch_ids(tokenizer, documents)
            for i, ids in zip(positions, encoded, strict=True):
                rows[i] = _finish_text_ids(ids, cap, eos_id)
        if use_arrow:
            table = _raw_text_table(rows, positions)
            if table is not None:
                return table
        masks = [rejection["attention_mask"]] * len(texts)
        for i in positions:
            masks[i] = [1] * len(rows[i])
        return {"input_ids": rows, "attention_mask": masks}

    return process_batch if batched else process_row


# The cache key recursively includes the source of process_batch and these helpers. Leave the
# ordinary map unchanged; a detached worker may specialize only the original raw-ID implementation.
# Dill includes source positions in the serialized callbacks. Keep these worker-only imports after the existing
# factory so already-written HF shard fingerprints and metadata stay valid.
import builtins  # noqa: E402
from types import FunctionType  # noqa: E402

_TEXT_HELPERS = {
    fn.__name__: (fn, fn.__code__) for fn in (_raw_batch_ids, _finish_text_ids, _raw_text_table, build_rejection_row)
}


def raw_text_worker_tokenizer(callback):
    """Recover the tokenizer only from an unmodified, built-in batched text callback."""
    if (
        type(callback) is not FunctionType
        or callback.__dict__
        or callback.__defaults__
        or callback.__kwdefaults__
        or callback.__module__ != __name__
        or callback.__qualname__ != "build_text_row_processor.<locals>.process_batch"
        or callback.__code__ not in build_text_row_processor.__code__.co_consts
        or not callback.__closure__
    ):
        return None
    namespace = callback.__globals__
    if any(namespace.get(name) is not fn or fn.__code__ is not code for name, (fn, code) in _TEXT_HELPERS.items()):
        return None
    for name in callback.__code__.co_names:
        if name in globals():
            if namespace.get(name) is not globals()[name]:
                return None
        elif hasattr(builtins, name):
            if namespace.get(name, callback.__builtins__.get(name)) is not getattr(builtins, name):
                return None
        elif name in namespace:
            return None
    try:
        captured = dict(
            zip(callback.__code__.co_freevars, (cell.cell_contents for cell in callback.__closure__), strict=True)
        )
    except ValueError:
        return None  # A user may construct a function with an empty cell.
    tokenizer = captured.pop("tokenizer", None)
    return tokenizer if all(type(value) in (str, int, bool, type(None)) for value in captured.values()) else None


def with_worker_text_encoder(callback, tokenizer, encode, close):
    """Specialize raw IDs on one worker copy while preserving live global and builtin lookups."""
    namespace = callback.__globals__
    original, original_code = _TEXT_HELPERS["_raw_batch_ids"]

    def worker_ids(current, documents):
        if current is not tokenizer:
            return namespace["_raw_batch_ids"](current, documents)
        threshold = current.model_max_length
        rows = encode(documents)
        if rows is None:
            rows = namespace["_raw_batch_ids"](current, documents)
        else:
            for ids in rows:
                current._eventual_warn_about_too_long_sequence(ids, max_length=None, verbose=True)
        # A length warning can synchronously run an arbitrary application handler on either route.
        # Retire this immutable plan after that batch, even if the handler changed the threshold.
        if type(threshold) is not int or any(len(row) > threshold for row in rows):
            close()
        return rows

    class WorkerGlobals(dict):
        def __missing__(self, name):
            value = namespace[name]
            if name == "_raw_batch_ids" and value is original and value.__code__ is original_code:
                return worker_ids
            if name in _TEXT_HELPERS:
                function, code = _TEXT_HELPERS[name]
                if value is not function or function.__code__ is not code:
                    close()
            return value

    # A copied dict would silently discard a later application override, including one installed
    # by a logging handler during a warning. Keep every subsequent LOAD_GLOBAL tied to this task.
    worker = FunctionType(
        callback.__code__,
        WorkerGlobals(__builtins__=callback.__builtins__),
        callback.__name__,
        callback.__defaults__,
        callback.__closure__,
    )
    return functools.update_wrapper(worker, callback)
