"""Give each detached, eligible HF map task its own optional text encoder and an operation-local build."""

import os
import platform
import struct
import sys
import weakref
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from multiprocess import get_all_start_methods, get_start_method

from halo import hardware
from halo.data.pipeline.native_text_source.build import get_or_build
from halo.data.pipeline.native_text_source.encoder import WorkerTextEncoder, encoder_settings
from halo.data.pipeline.text_rows import raw_text_worker_tokenizer, with_worker_text_encoder
from halo.data.preprocessed.text_shards import is_plain_text_worker_dataset


@dataclass(frozen=True)
class _Operation:
    parent_pid: int
    directory: Path
    cache_key: str
    workers: int


_operation: ContextVar[_Operation | None] = ContextVar("halo_text_worker_operation", default=None)


def _supports_fork_workers(workers: int) -> bool:
    if (
        sys.platform != "linux"
        or platform.machine() not in ("x86_64", "amd64")
        or struct.calcsize("P") != 8
        or not hasattr(os, "sched_getaffinity")
        or not isinstance(workers, int)
        or workers < 2
    ):
        return False
    try:
        return (
            workers <= len(os.sched_getaffinity(0))
            and (get_start_method(allow_none=True) or get_all_start_methods()[0]) == "fork"
        )
    except (OSError, ValueError):
        return False


@contextmanager
def text_worker_operation(callback, dataset, workers: int, cache_key: str):
    """Only real fork children inherit this context. Warm-cache hits never invoke a compiler."""
    if (
        callback is None
        or not _supports_fork_workers(workers)
        or not is_plain_text_worker_dataset(dataset)
        or raw_text_worker_tokenizer(callback) is None
    ):
        yield
        return
    try:
        scratch = TemporaryDirectory(prefix="halo-text-encoder-", ignore_cleanup_errors=True)
    except OSError:
        yield
        return
    token = _operation.set(_Operation(os.getpid(), Path(scratch.name), cache_key, workers))
    try:
        yield
    finally:
        _operation.reset(token)
        with suppress(OSError):
            scratch.cleanup()


def restore_text_worker(callback, cache_key: str, payload_bytes: int):
    """Attach native state after this worker has independently unpickled the original callback and tokenizer."""
    operation = _operation.get()
    if operation is None or operation.parent_pid != os.getppid() or operation.cache_key != cache_key:
        return callback
    tokenizer = raw_text_worker_tokenizer(callback)
    if tokenizer is None:
        return callback
    try:
        settings = encoder_settings(tokenizer)
        if settings is None:
            return callback
        # Reserve headroom for the compiler, each worker's vocabulary and its maximum text batch.
        # The payload contains the uncompressed model and the vocabulary table has one Python/C++ entry per token.
        available = hardware.available_process_ram_bytes() or 0
        budget = available // (2 * operation.workers)
        vocab_size = tokenizer.backend_tokenizer.get_vocab_size(with_added_tokens=False)
        table_bytes = (64 << 20) + 12 * payload_bytes + 512 * vocab_size
        if budget <= table_bytes:
            return callback
        library = get_or_build(operation.directory, operation.workers)
        if library is None:
            return callback
        encoder = WorkerTextEncoder(tokenizer, library, settings, (budget - table_bytes) // 256)
    except (OSError, ValueError, TypeError, AttributeError, MemoryError, OverflowError, RecursionError):
        return callback
    worker = with_worker_text_encoder(callback, tokenizer, encoder.try_encode, encoder.close)
    weakref.finalize(worker, encoder.close)
    return worker
