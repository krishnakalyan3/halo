"""Contiguous Arrow text shards for the workers of a raw-text tokenization map."""

from bisect import bisect_left
from itertools import pairwise

import numpy as np
import pyarrow as pa
from datasets import Dataset
from tokenizers import Tokenizer
from tokenizers.models import BPE, Unigram
from transformers import TokenizersBackend

from halo.data.pipeline.map_cache_key import dataset_identity_key, keyed_by_fingerprint, stamp_cache_key


def _byte_boundaries(column: pa.ChunkedArray, workers: int) -> list[int]:
    """Locate cumulative UTF-8 byte targets in Arrow's sorted offsets without reading the text payload."""
    dtype = np.dtype("int64" if pa.types.is_large_string(column.type) else "int32")
    offsets = []
    total_bytes = [0]
    total_rows = [0]
    for chunk in column.chunks:
        if len(chunk):
            chunk_offsets = np.frombuffer(chunk.buffers()[1], dtype, len(chunk) + 1, chunk.offset * dtype.itemsize)
            offsets.append(chunk_offsets)
            total_bytes.append(total_bytes[-1] + int(chunk_offsets[-1]) - int(chunk_offsets[0]))
            total_rows.append(total_rows[-1] + len(chunk))

    boundaries = [0]
    for worker in range(1, workers):
        target = worker * total_bytes[-1] // workers
        if not target:
            return []
        i = bisect_left(total_bytes, target) - 1
        local = int(offsets[i][0]) + target - total_bytes[i]
        boundary = total_rows[i] + int(offsets[i].searchsorted(local))
        if boundary <= boundaries[-1] or boundary >= len(column):
            return []  # A single document would occupy multiple workers.
        boundaries.append(boundary)
    return [*boundaries, len(column)]


class _TextShardView(Dataset):
    """Datasets.map calls shard() on the driver and sends ordinary contiguous Dataset slices to its pool."""

    def __init__(self, source: Dataset, boundaries: list[int]):
        super().__init__(source.data, info=source.info, split=source.split, fingerprint=source._fingerprint)
        self._boundaries = boundaries

    def shard(self, num_shards: int, index: int, contiguous: bool = True, **kwargs) -> Dataset:
        if contiguous and num_shards == len(self._boundaries) - 1 and 0 <= index < num_shards:
            return self.select(range(self._boundaries[index], self._boundaries[index + 1]), **kwargs)
        return super().shard(num_shards, index, contiguous=contiguous, **kwargs)


def _overrides_methods(instance) -> bool:
    return any(callable(getattr(type(instance), name, None)) for name in vars(instance))


def uses_standard_dataset_methods(dataset: Dataset) -> bool:
    """A fresh shard view would discard methods supplied by a subclass or by the caller on this instance."""
    return type(dataset) is Dataset and not _overrides_methods(dataset)


def is_plain_text_worker_dataset(dataset: Dataset) -> bool:
    """A Halo shard view or an unmodified HF Dataset can launch the ordinary forked raw-text workers."""
    return type(dataset) is _TextShardView or uses_standard_dataset_methods(dataset)


def can_batch_raw_text(dataset: Dataset, tokenizer, text_field: str) -> bool:
    """Batch plain columns and deterministic native encoders. A row transform may depend on its input batch size."""
    if (
        not uses_standard_dataset_methods(dataset)
        or dataset.format["type"] is not None
        or text_field not in dataset.format["columns"]
        or type(tokenizer) is not TokenizersBackend
        or type(tokenizer.backend_tokenizer) is not Tokenizer
        or hasattr(tokenizer, "_switch_to_input_mode")
        or _overrides_methods(tokenizer)
        or _overrides_methods(tokenizer.backend_tokenizer)
    ):
        return False
    backend = tokenizer.backend_tokenizer
    # A Python normalization or splitting callback may keep state across single-document calls.
    # Native components serialize their settings, including nested sequences. Python callbacks raise Exception.
    for component in (backend.normalizer, backend.pre_tokenizer):
        if component is not None:
            try:
                component.__getstate__()
            except Exception:
                return False
    model = backend.model
    # BPE dropout and Unigram sampling retain their original per-document RNG scheduling.
    return not ((isinstance(model, BPE) and model.dropout) or (isinstance(model, Unigram) and model.alpha is not None))


def byte_balanced_text_view(dataset: Dataset, tokenizer, text_field: str, append_eos: bool, workers: int) -> Dataset:
    """Use byte-balanced workers where every row writes nonempty, consistently typed integer lists."""
    if (
        workers < 2
        or len(dataset) <= workers
        or not can_batch_raw_text(dataset, tokenizer, text_field)
        or dataset._indices is not None
        or dataset.list_indexes()
        or set(dataset.format["columns"]) != set(dataset.column_names)
        or {"input_ids", "attention_mask"}.intersection(dataset.column_names)
        or not append_eos
        or tokenizer.eos_token_id is None
    ):
        return dataset
    text = dataset.data.column(text_field)
    if not (pa.types.is_string(text.type) or pa.types.is_large_string(text.type)):
        return dataset
    boundaries = _byte_boundaries(text, workers)
    if not boundaries:
        return dataset
    width, remainder = divmod(len(dataset), workers)
    if all(stop == i * width + min(i, remainder) for i, stop in enumerate(boundaries)):
        return dataset
    if any(stop - start > 2 * (width + bool(remainder)) for start, stop in pairwise(boundaries)):
        return dataset  # Per-row Python work still matters when one part of the corpus is mostly short documents.
    # Datasets infers input_ids separately in each shard. Tokenizers requiring its int64 fallback keep the
    # original shard boundaries, since the first wider ID can determine when the writer chooses that type.
    if max(tokenizer.get_vocab().values(), default=0) > np.iinfo(np.int32).max:
        return dataset
    view = _TextShardView(dataset, boundaries)
    source_key = dataset_identity_key(keyed_by_fingerprint(dataset))
    # The HF wrapper's special-token splitting flag is absent from the native tokenizer's serialized model.
    stamp_cache_key(view, f"{source_key}|utf8-shards-v1:{boundaries}|split-special:{tokenizer.split_special_tokens}")
    return view
