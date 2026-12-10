"""The local reader returns the canonical HF cache and defers unsupported files and errors to Arrow."""

import hashlib
import os
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import load_dataset
from datasets.exceptions import DatasetGenerationError

from halo.data.sources import parquet_loading, parquet_pages
from halo.data.sources.loading import load_dataset_from_source


def _table(label="old"):
    return pa.table(
        {
            "key": [str(n) for n in range(2048)],
            "body": [None if n % 13 == 0 else "" if n % 7 == 0 else label + "α\0" + str(n % 91) for n in range(2048)],
        }
    )


@pytest.fixture
def page_path(tmp_path, monkeypatch):
    path = tmp_path / "data.parquet"
    pq.write_table(_table(), path, data_page_size=512, write_batch_size=32)
    monkeypatch.setattr(parquet_loading, "_MIN_PARQUET_BYTES", 0)
    monkeypatch.setattr(parquet_loading, "available_cpu_count", lambda: 4)
    monkeypatch.setattr(parquet_loading, "available_process_ram_bytes", lambda: 8 << 30)
    arrow = SimpleNamespace(cpu_count=lambda: 4, ArrowException=pa.ArrowException)
    monkeypatch.setattr(parquet_loading, "pa", arrow)
    return path


def test_page_groups_publish_the_regular_hf_cache(page_path, tmp_path, monkeypatch):
    decoded = []
    real = parquet_loading.read_pages

    def observe(*args):
        table = real(*args)
        decoded.append(table)
        return table

    monkeypatch.setattr(parquet_loading, "read_pages", observe)
    first = load_dataset_from_source(str(page_path))["train"]
    assert len(decoded) == 1 and decoded[0].equals(_table(), check_metadata=True)
    filename = Path(first.cache_files[0]["filename"])
    stamp = filename.stat()
    warm = load_dataset("parquet", data_files=str(page_path), keep_in_memory=False)["train"]
    assert first.cache_files == warm.cache_files and first._fingerprint == warm._fingerprint
    assert (filename.stat().st_ino, filename.stat().st_mtime_ns) == (stamp.st_ino, stamp.st_mtime_ns)
    independent = load_dataset("parquet", data_files=str(page_path), cache_dir=str(tmp_path / "independent"))["train"]
    assert first.data.table.equals(independent.data.table, check_metadata=True)
    assert (
        hashlib.sha256(filename.read_bytes()).digest()
        == hashlib.sha256(Path(independent.cache_files[0]["filename"]).read_bytes()).digest()
    )
    assert len(decoded) == 1


@pytest.mark.parametrize("config", [{"data_page_version": "2.0"}, {"row_group_size": 173}, {"compression": "gzip"}])
def test_unsupported_layout_uses_original_reader(page_path, monkeypatch, config):
    pq.write_table(_table(), page_path, **config)

    def unexpected(*args):
        pytest.fail("Unsupported layout dispatched a parallel page decode")

    monkeypatch.setattr(parquet_pages, "_decode", unexpected)
    assert load_dataset_from_source(str(page_path))["train"].data.table.equals(_table(), check_metadata=False)


@pytest.mark.parametrize("limited", ["arrow", "cpu", "memory"])
def test_one_core_or_low_memory_defers_before_builder_creation(page_path, monkeypatch, limited):
    if limited == "arrow":
        monkeypatch.setattr(parquet_loading.pa, "cpu_count", lambda: 1)
    elif limited == "cpu":
        monkeypatch.setattr(parquet_loading, "available_cpu_count", lambda: 1)
    else:
        monkeypatch.setattr(parquet_loading, "available_process_ram_bytes", lambda: 4096)
    assert parquet_loading.try_local_parquet(str(page_path)) is None


def test_dictionary_expansion_declined_before_allocating_arrays(page_path, monkeypatch):
    repeated = pa.table({"name": ["a" * 32768] * 512, "key": [str(i) for i in range(512)]})
    pq.write_table(repeated, page_path, use_dictionary=True, data_page_size=1024, write_batch_size=8)

    def unexpected(*args):
        pytest.fail("A dictionary exceeding the writer's working budget dispatched a decoder")

    monkeypatch.setattr(parquet_pages, "_decode", unexpected)
    identity = parquet_pages.file_identity(page_path.stat())
    with pytest.raises(parquet_pages.UnsupportedPages, match="memory budget"):
        parquet_pages.read_pages(str(page_path), identity, 4, 32 << 20)


@pytest.mark.parametrize("replace", [True, False])
def test_source_change_discards_partial_cache_and_resolves_key_again(page_path, monkeypatch, replace):
    replacement = page_path.with_suffix(".next")
    current = _table("replacement")
    pq.write_table(current, replacement, data_page_size=512, write_batch_size=32)
    # Deterministically change the path after header discovery, while work is still private to the builder.
    real = parquet_pages._check_memory

    def replace_after_plan(*args):
        real(*args)
        if replace:
            os.replace(replacement, page_path)
        else:
            page_path.write_bytes(replacement.read_bytes())

    monkeypatch.setattr(parquet_pages, "_check_memory", replace_after_plan)
    actual = load_dataset_from_source(str(page_path))["train"]
    replay = load_dataset("parquet", data_files=str(page_path))["train"]
    assert actual.cache_files == replay.cache_files and actual._fingerprint == replay._fingerprint
    assert actual.data.table.equals(current, check_metadata=False)


def test_corrupt_page_keeps_the_packaged_error_chain(page_path, tmp_path):
    data = bytearray(page_path.read_bytes())
    body = pq.read_metadata(page_path).row_group(0).column(0).data_page_offset
    data[body] = 0x0F
    page_path.write_bytes(data)

    def causes(error):
        chain = []
        while error:
            chain.append((type(error), str(error)))
            error = error.__cause__
        return chain

    with pytest.raises(DatasetGenerationError) as stock:
        load_dataset("parquet", data_files=str(page_path), cache_dir=str(tmp_path / "stock"))
    with pytest.raises(DatasetGenerationError) as candidate:
        load_dataset_from_source(str(page_path))
    assert causes(candidate.value) == causes(stock.value)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
