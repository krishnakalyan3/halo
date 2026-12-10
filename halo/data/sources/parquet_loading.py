"""Keep Hugging Face's Parquet builder and cache while parallelizing eligible local file reads."""

import os
import stat
from pathlib import Path

import pyarrow as pa
from datasets import DownloadMode, VerificationMode, config, load_dataset_builder
from datasets.builder import Key
from datasets.exceptions import DatasetGenerationError
from datasets.packaged_modules.parquet.parquet import Parquet

from halo.data.sources.parquet_pages import SourceChanged, check_source, file_identity, read_pages
from halo.hardware import available_cpu_count, available_process_ram_bytes

_MIN_PARQUET_BYTES = 8 << 20
_MAX_PARQUET_BYTES = 1 << 30


def try_local_parquet(path):
    """Return a normal disk-backed DatasetDict, or defer to the caller's ordinary source dispatch."""
    if (
        not hasattr(os, "pread")
        or "://" in path
        or "::" in path
        or any("=" in part for part in Path(path).parent.parts)
    ):
        return None
    try:
        source = os.stat(path)
    except OSError:
        return None
    if not stat.S_ISREG(source.st_mode) or not _MIN_PARQUET_BYTES <= source.st_size <= _MAX_PARQUET_BYTES:
        return None
    workers = min(8, pa.cpu_count(), available_cpu_count())
    if workers < 2 or Path("parquet", config.DATASET_STATE_JSON_FILENAME).exists():
        return None
    budget = min(4 << 30, (available_process_ram_bytes() or 0) // 2)
    if 2 * source.st_size > budget:
        return None
    identity = file_identity(source)
    # These are the public load_dataset defaults for a non-streaming local file. The canonical
    # builder still infers features, casts, locks, checks and publishes its own normal cache.
    mode = DownloadMode.REUSE_DATASET_IF_EXISTS
    builder = load_dataset_builder("parquet", data_files=path, download_mode=mode)
    if type(builder) is not Parquet:
        return None
    original = builder._generate_tables

    def generate(files, row_groups_list):
        settings = builder.config
        if (
            len(files) == 1
            and row_groups_list == [None]
            and os.path.abspath(files[0]) == os.path.abspath(path)
            and settings.on_bad_files == "error"
            and all(
                getattr(settings, name, True) is None
                for name in ("batch_size", "columns", "features", "filters", "fragment_scan_options")
            )
        ):
            try:
                table = read_pages(path, identity, workers, budget)
            except SourceChanged:
                raise
            except (pa.ArrowException, OSError, ValueError, OverflowError, RuntimeError):
                pass  # Let the original reader own unsupported layouts and corrupt-file errors.
            else:
                yield Key(0, 0), builder._cast_table(table)
                check_source(path, identity)
                return
        check_source(path, identity)
        yield from original(files, row_groups_list)
        check_source(path, identity)

    # Modify only this fresh builder. Warm caches skip the generator entirely.
    builder._generate_tables = generate
    try:
        builder.download_and_prepare(download_mode=mode, verification_mode=VerificationMode.BASIC_CHECKS)
    except DatasetGenerationError as error:
        if isinstance(error.__cause__, SourceChanged):
            return None  # HF discarded its incomplete cache. Resolve the current input and its cache key again.
        raise
    try:
        check_source(path, identity)
    except SourceChanged:
        return None
    return builder.as_dataset(in_memory=False)
