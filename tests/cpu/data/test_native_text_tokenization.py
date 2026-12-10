"""The optional native raw-text worker preserves public HF calls, output, ownership and cache behavior."""

import hashlib
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import CodeType, FunctionType, SimpleNamespace
from unittest.mock import patch

import multiprocess
import pytest
from datasets import Dataset
from tokenizers import Regex, Tokenizer, models, pre_tokenizers, processors
from transformers import TokenizersBackend

from halo import hardware
from halo.data.pipeline import text_rows
from halo.data.pipeline.coordinated_map import _PickledOnceCallable, coordinated_map, scratch_dataset_maps
from halo.data.pipeline.native_text_source import build, encoder, worker
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset


def _tokenizer(max_length=1000):
    model = models.BPE(
        vocab={"a": 0, "b": 1, "ab": 2, "abc": 3, "[UNK]": 4, "<EOS>": 5},
        merges=[("a", "b")],
        ignore_merges=True,
        unk_token="[UNK]",
    )
    backend = Tokenizer(model)
    backend.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(r".+"), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tokenizer = TokenizersBackend(tokenizer_object=backend, eos_token="<EOS>", model_max_length=max_length)
    tokenizer.backend_tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)
    return tokenizer


def _callback(tokenizer):
    return text_rows.build_text_row_processor(tokenizer, 128, truncate=False, batched=True, arrow_batch=True)


def _require_compilers():
    if (
        sys.platform != "linux"
        or len(os.sched_getaffinity(0)) < 2
        or not shutil.which("gcc")
        or not shutil.which("g++")
        or multiprocess.get_start_method() != "fork"
    ):
        pytest.skip("needs Linux, fork and two CPUs with GCC and G++")


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    _require_compilers()
    directory = tmp_path_factory.mktemp("native-text-build")
    with patch.object(build, "_compile", wraps=build._compile) as compiler:
        result = build.get_or_build(directory, 2)
    assert result is not None
    jobs = [args.args[0] for args in compiler.call_args_list]
    compile_jobs = [job for job in jobs if "-c" in job]
    assert len(compile_jobs) == 49 and len(jobs) == 51
    for job in compile_jobs:
        name = job[job.index("-c") + 1].name
        assert [flag for flag in job if flag in ("-O2", "-O0")] == ["-O0" if name == "regparse.c" else "-O2"]
    before = result.stat()
    assert build.get_or_build(directory, 2) == result and result.stat().st_mtime_ns == before.st_mtime_ns
    return result


def test_original_model_handles_misses_and_declined_batches(library):
    tokenizer = _tokenizer()
    native = encoder.WorkerTextEncoder(tokenizer, library, encoder.encoder_settings(tokenizer), max_batch_chars=30)
    try:
        docs = ["abc", "abab", "é𐐀", "", "a"]
        assert native.try_encode(docs) == [
            tokenizer.backend_tokenizer.encode(d, add_special_tokens=False).ids for d in docs
        ]
        assert native.try_encode(["<EOS>"]) is None and native.try_encode(["a" * 31]) is None
    finally:
        native.close()
    assert native.try_encode(["a"]) is None


def _replacement(tokenizer, documents):
    return [[900 + len(d)] for d in documents]


def test_rebound_callback_globals_are_preserved(monkeypatch):
    callback = _callback(_tokenizer())
    rebound = FunctionType(
        callback.__code__,
        {**callback.__globals__, "_raw_batch_ids": _replacement},
        callback.__name__,
        callback.__defaults__,
        callback.__closure__,
    )
    rebound.__qualname__ = callback.__qualname__
    assert text_rows.raw_text_worker_tokenizer(rebound) is None
    monkeypatch.setattr(text_rows._raw_batch_ids, "__code__", _replacement.__code__)
    assert text_rows.raw_text_worker_tokenizer(callback) is None
    assert callback({"text": ["abc"]})["input_ids"].to_pylist() == [[903, 5]]


@pytest.mark.parametrize("attribute", ["encode_batch_fast", "get_vocab"])
def test_public_backend_class_methods_remain_authoritative(monkeypatch, library, attribute):
    tokenizer = _tokenizer()
    native = encoder.WorkerTextEncoder(tokenizer, library, encoder.encoder_settings(tokenizer), max_batch_chars=1000)

    def patched(backend, docs=None, **kwargs):
        return [SimpleNamespace(ids=[901]) for _ in docs] if docs is not None else {"a": 901}

    monkeypatch.setattr(Tokenizer, attribute, patched)
    try:
        assert encoder.encoder_settings(tokenizer) is None and native.try_encode(["abc"]) is None
        actual = text_rows._raw_batch_ids(tokenizer, ["abc"])
        assert actual == ([[901]] if attribute == "encode_batch_fast" else [[3]])
    finally:
        native.close()


def test_python_bpe_property_cannot_admit_a_different_rust_model(monkeypatch):
    tokenizer = _tokenizer()
    tokenizer.backend_tokenizer.model = models.BPE({"a": 0, "b": 1, "ab": 2}, [], ignore_merges=False)
    monkeypatch.setattr(models.BPE, "ignore_merges", property(lambda self: True))
    assert encoder.encoder_settings(tokenizer) is None
    assert text_rows._raw_batch_ids(tokenizer, ["ab"]) == [[0, 1]]


def test_failed_or_unavailable_build_uses_public_encoder(monkeypatch, tmp_path):
    monkeypatch.setenv("PATH", str(tmp_path))
    assert build.get_or_build(tmp_path, 2) is None and (tmp_path / "unavailable").is_file()
    assert build.get_or_build(tmp_path, 2) is None
    assert build.get_or_build(tmp_path / "absent-parent" / "scratch", 2) is None


def test_worker_context_preserves_inline_unsupported_and_low_memory_callbacks(monkeypatch, tmp_path):
    callback = _callback(_tokenizer())
    ds = Dataset.from_dict({"text": ["a", "ab"]})
    with worker.text_worker_operation(callback, ds, 1, "cache"):
        assert worker.restore_text_worker(callback, "cache", 42) is callback
    with monkeypatch.context() as changed:
        changed.setattr(sys, "platform", "darwin")
        with worker.text_worker_operation(callback, ds, 2, "cache"):
            assert worker._operation.get() is None

    def unwritable(*args, **kwargs):
        raise PermissionError("No writable temporary directory")

    with monkeypatch.context() as changed:
        changed.setattr(worker, "TemporaryDirectory", unwritable)
        with worker.text_worker_operation(callback, ds, 2, "cache"):
            assert worker._operation.get() is None
    ctx = worker._operation.set(worker._Operation(os.getppid(), tmp_path, "cache", 2))
    try:
        monkeypatch.setattr(hardware, "available_process_ram_bytes", lambda: 1)
        assert worker.restore_text_worker(callback, "cache", 42) is callback and not list(tmp_path.iterdir())
    finally:
        worker._operation.reset(ctx)


def test_cold_normal_entry_point_then_warm_cache(monkeypatch, tmp_path):
    _require_compilers()
    tokenizer = _tokenizer()
    ds = Dataset.from_dict({"text": ["abc", "abab", "", "a", None, "é𐐀", "ab", "abc"] * 8})
    config = PreprocessingConfig(
        model_name_or_path="synthetic", mode="text", text_field="text", max_length=128, num_proc=2
    )
    events = tmp_path / "worker-pids"
    encode = encoder.WorkerTextEncoder.try_encode

    def observe(self, documents):
        rows = encode(self, documents)
        if rows is not None:
            with events.open("a") as f:
                f.write(f"{os.getpid()}\n")
        return rows

    monkeypatch.setattr(encoder.WorkerTextEncoder, "try_encode", observe)
    monkeypatch.setattr(hardware, "available_process_ram_bytes", lambda: 4 << 30)
    with scratch_dataset_maps(str(tmp_path / "cache")):
        expected = [tokenizer.backend_tokenizer.encode(s, add_special_tokens=False).ids + [5] for s in ds["text"] if s]
        first = tokenize_dataset(ds, tokenizer, config)
        assert first["input_ids"][:] == expected and first["attention_mask"][:] == [[1] * len(v) for v in expected]
        workers = events.read_text().splitlines()
        assert len(set(workers)) == 2 and str(os.getpid()) not in workers
        second = tokenize_dataset(ds, tokenizer, config)
        assert second["input_ids"][:] == expected and events.read_text().splitlines() == workers


def test_warning_installed_module_helper_is_observed_in_the_same_map(monkeypatch, tmp_path):
    _require_compilers()
    tokenizer = _tokenizer(max_length=1)
    log = logging.getLogger("transformers.tokenization_utils_base")

    class ApplicationHandler(logging.Handler):
        def emit(self, record):
            if "sequence length" in record.getMessage():
                text_rows._raw_batch_ids = _replacement

    handler = ApplicationHandler()
    log.addHandler(handler)
    monkeypatch.setattr(hardware, "available_process_ram_bytes", lambda: 4 << 30)
    try:
        ds = Dataset.from_dict({"text": ["baba", "abc", "abc", "abc"] * 2})
        with scratch_dataset_maps(str(tmp_path / "cache")):
            out = coordinated_map(
                ds, _callback(tokenizer), num_proc=2, batched=True, batch_size=1, remove_columns=["text"]
            )
            assert out["input_ids"][:] == [[1, 2, 0, 5], [903, 5], [903, 5], [903, 5]] * 2
    finally:
        log.removeHandler(handler)


def test_historical_text_shards_keep_their_hf_fingerprint_and_bytes(tmp_path):
    # The pre-native text processor's Git blob lets us run its actual historical code under the
    # current absolute module path. Dill serializes filename and line numbers into HF fingerprints.
    git = shutil.which("git")
    if git is None:
        pytest.skip("Historical-source test requires Git")
    checkout = Path(text_rows.__file__).resolve().parents[3]
    source = subprocess.run(
        [git, "-C", str(checkout), "cat-file", "blob", "0df9baf88c2d4306e8be260950816a02679c694e"],
        capture_output=True,
    )
    if source.returncode:
        pytest.skip("Historical text processor is unavailable in this source distribution")
    factory = text_rows.build_text_row_processor
    module = compile(source.stdout, factory.__code__.co_filename, "exec", dont_inherit=True)
    previous_code = next(
        obj for obj in module.co_consts if isinstance(obj, CodeType) and obj.co_name == factory.__name__
    )
    historical = FunctionType(previous_code, factory.__globals__, factory.__name__, factory.__defaults__)
    historical.__kwdefaults__ = factory.__kwdefaults__
    tokenizer = _tokenizer()
    dataset = Dataset.from_dict({"text": ["a", "ab", "abc", "b", "ab", "abc"]})

    def bake(processor, directory):
        callback = processor(tokenizer, 128, truncate=False, batched=True, arrow_batch=True)
        wrapped = _PickledOnceCallable(callback, None, "same-input-and-options")
        directory.mkdir(exist_ok=True)
        output = dataset.map(
            wrapped, batched=True, num_proc=2, remove_columns=["text"], cache_file_name=str(directory / "rows.arrow")
        )
        shards = sorted(directory.glob("*.arrow"))
        assert len(shards) == 2
        receipts = [
            (hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_ino, path.stat().st_mtime_ns)
            for path in shards
        ]
        return output._fingerprint, receipts, shards

    old_dir = tmp_path / "historical"
    new_dir = tmp_path / "current"
    old_fingerprint, old_receipts, old_files = bake(historical, old_dir)
    new_fingerprint, new_receipts, _ = bake(factory, new_dir)
    assert old_fingerprint == new_fingerprint
    assert [record[0] for record in old_receipts] == [record[0] for record in new_receipts]
    assert bake(factory, old_dir)[:2] == (old_fingerprint, old_receipts)
    assert bake(historical, new_dir)[:2] == (new_fingerprint, new_receipts)

    old_files[0].unlink()
    mixed_fingerprint, mixed_receipts, _ = bake(factory, old_dir)
    assert mixed_fingerprint == old_fingerprint
    assert mixed_receipts[0][0] == old_receipts[0][0]
    assert mixed_receipts[1] == old_receipts[1]
    assert bake(historical, old_dir)[:2] == (old_fingerprint, mixed_receipts)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
