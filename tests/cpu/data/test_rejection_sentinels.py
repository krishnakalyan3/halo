#!/usr/bin/env python
"""Rejection sentinels keep Arrow types stable across map workers: an all-None or all-``[]`` row infers ``null`` or
``list<null>``, which raises ``TypeError`` against real ``list<int64>`` shards. :func:`build_rejection_row` and
:func:`blank_conversation` carry real types; the VLM map pins its schema via ``features=``."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import MethodType

import pyarrow as pa
import pytest
from datasets import Dataset, Features, List, Value
from tokenizers import Tokenizer, normalizers, pre_tokenizers
from tokenizers.models import BPE, Unigram, WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import TokenizersBackend

import halo.data.pipeline.text_rows as text_rows
from halo.configs.grpo_online import OnlineGRPOScriptArguments
from halo.data.pipeline.coordinated_map import coordinated_map, coordinated_map_and_filter
from halo.data.pipeline.rejected_rows import blank_conversation, build_rejection_row, is_valid_example
from halo.data.pipeline.text_rows import build_chat_row_processor, build_text_row_processor
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.text_shards import byte_balanced_text_view, can_batch_raw_text
from halo.data.preprocessed.tokenization import tokenize_dataset, tokenize_vlm_dataset
from halo.data.turn_markers import resolve_eos_token_ids
from scripts.training.grpo.online import build_rlvr_row_fn
from tests.common.vlm_fakes import FakeVLMProcessorBase


@pytest.fixture(autouse=True)
def _isolated_datasets_cache(tmp_path, monkeypatch):
    """A fresh coordinated-op cache: a stale hit would skip the map under test."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))


class _WordTokenizer:
    """Deterministic whitespace tokenizer with the surface the LLM/text processors need."""

    name_or_path = "org/word-tokenizer"
    vocab_size = 32000
    bos_token = None
    bos_token_id = None
    eos_token_id = 7
    chat_template = "{{ messages }}"

    def __len__(self):
        return self.vocab_size

    def __call__(self, text, add_special_tokens=True, truncation=False, padding=False, max_length=None, **kwargs):
        ids = [2 + (i % 97) for i, _ in enumerate(text.split())]
        if truncation and max_length is not None:
            ids = ids[:max_length]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    def apply_chat_template(self, conversation, tokenize=False, add_generation_prompt=False, **kwargs):
        def text(content):
            return content if isinstance(content, str) else " ".join(part["text"] for part in content)

        return " ".join(text(m["content"]) for m in conversation)

    def decode(self, ids, **kwargs):
        return " ".join("w" for _ in ids)


# The crash shape: worker 0's first writer batch is entirely rejected while real rows land in a later batch of the same
# worker (an all-rejected shard alone is null-promoted at concatenation).
_WRITER_BATCH = 1000  # datasets' default writer_batch_size
_HALF = _WRITER_BATCH + 100
_NUM_REJECTED = _WRITER_BATCH + 50  # worker 0: batch 1 all-rejected, batch 2 mixes rejected + real
_NUM_VALID = 2 * _HALF - _NUM_REJECTED


def _chat_dataset(num_over_length: int, num_valid: int, over_words: int, valid_words: int) -> Dataset:
    """First ``num_over_length`` rows render to ``over_words`` tokens, the rest to ``valid_words``."""
    rows = [{"messages": [{"role": "user", "content": " ".join(["w"] * over_words)}]} for _ in range(num_over_length)]
    rows += [{"messages": [{"role": "user", "content": " ".join(["w"] * valid_words)}]} for _ in range(num_valid)]
    return Dataset.from_list(rows)


def test_sentinel_is_one_element_typed_row():
    """Never None and never []; attention_mask is exactly [0], the drop marker."""
    sentinel = build_rejection_row(_WordTokenizer(), truncation=True, padding=False, max_length=8)
    assert set(sentinel) == {"input_ids", "attention_mask"}
    assert sentinel["attention_mask"] == [0]
    assert sentinel["input_ids"] == [2]  # first token of the tokenized sample text
    for values in sentinel.values():
        assert isinstance(values, list) and len(values) == 1
        assert all(isinstance(v, int) for v in values)


def test_sentinel_batch_infers_real_arrow_types():
    sentinel = build_rejection_row(_WordTokenizer())
    ds = Dataset.from_list([dict(sentinel) for _ in range(4)])
    for column in ("input_ids", "attention_mask"):
        arrow_type = ds.data.schema.field(column).type
        assert pa.types.is_list(arrow_type) or pa.types.is_large_list(arrow_type), (
            f"{column} inferred as {arrow_type}, not a list type"
        )
        assert not pa.types.is_null(arrow_type.value_type), (
            f"{column} element type inferred as null — the sentinel is not type-stable"
        )


def test_is_valid_example_predicate():
    """Keeps real rows, padded included, and drops the typed all-zero-mask row and the None row."""
    assert is_valid_example({"input_ids": [1, 2], "attention_mask": [1, 1]})
    assert is_valid_example({"input_ids": [1, 2, 0], "attention_mask": [1, 1, 0]})  # padded real row
    assert not is_valid_example(build_rejection_row(_WordTokenizer()))
    assert not is_valid_example({"input_ids": None, "attention_mask": None})
    # Non-sequence filter fields (prompt-style maps) are judged by content alone.
    assert is_valid_example({"prompt": "hello", "answer": "42"}, filter_field="prompt")
    assert not is_valid_example({"prompt": None, "answer": None}, filter_field="prompt")


def test_is_valid_example_blank_string_and_conversation_sentinels():
    """String and conversation columns reject via type-stable blank sentinels, which the predicate must drop."""
    assert not is_valid_example({"prompt": ""}, filter_field="prompt")
    assert not is_valid_example({"prompt": "  \n\t"}, filter_field="prompt")
    assert not is_valid_example({"prompt": []}, filter_field="prompt")
    # Blank conversation (the environmental_grpo sentinel): every message content blank.
    assert not is_valid_example({"prompt": [{"role": "user", "content": ""}]}, filter_field="prompt")
    assert not is_valid_example(
        {"prompt": [{"role": "system", "content": " "}, {"role": "user", "content": ""}]}, filter_field="prompt"
    )
    # Image-only content is content-bearing: content-part dicts are not messages.
    assert is_valid_example({"prompt": [{"role": "user", "content": "hi"}]}, filter_field="prompt")
    assert is_valid_example(
        {"prompt": [{"role": "user", "content": [{"type": "image", "image": "img0"}]}]}, filter_field="prompt"
    )
    assert is_valid_example(
        {"prompt": [{"role": "system", "content": ""}, {"role": "user", "content": "hi"}]}, filter_field="prompt"
    )


def test_blank_conversation_keeps_the_content_shape_and_is_dropped():
    """A string beside the real rows' part lists cannot share one Arrow column, so blanked text parts stay parts. A
    non-text part cannot be blanked into something the filter drops, so it is refused."""
    parts = [{"role": "user", "content": [{"type": "text", "text": "q"}, {"type": "text", "text": "r"}]}]
    blank = blank_conversation(parts)
    assert blank == [{"role": "user", "content": [{"type": "text", "text": ""}, {"type": "text", "text": ""}]}]
    assert not is_valid_example({"prompt": blank}, filter_field="prompt")
    assert is_valid_example({"prompt": parts}, filter_field="prompt")
    assert blank_conversation([{"role": "user", "content": "q", "name": "asker"}]) == [
        {"role": "user", "content": "", "name": "asker"}
    ]
    assert blank_conversation() == [{"role": "user", "content": ""}]
    # A turn without content stays so: "" does not fit a content column typed as a list of parts.
    assert blank_conversation([{"role": "assistant", "content": None}]) == [{"role": "assistant", "content": None}]
    with pytest.raises(ValueError, match="Only text content can be blanked"):
        blank_conversation([{"role": "user", "content": [{"type": "image", "image": "img0"}]}])


def test_blank_conversation_empties_every_part_a_template_writes_as_text():
    """A ``thinking`` part and a part with no type are text to a template, so a row holding one is dropped through its
    blank copy like any other. A ``thinking`` part's chunks are blanked in place."""
    think = {"type": "thinking", "text": None, "thinking": "Two and two."}
    answer = {"type": "text", "text": "4", "thinking": None}
    chunks = {"type": "thinking", "thinking": [{"type": "text", "text": "Two and two."}]}
    parts = [{"role": "assistant", "content": [think, answer, {"text": "bare"}, chunks]}]

    blank = blank_conversation(parts)

    assert blank == [
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "text": None, "thinking": ""},
                {"type": "text", "text": "", "thinking": None},
                {"text": ""},
                {"type": "thinking", "thinking": [{"type": "text", "text": ""}]},
            ],
        }
    ]
    assert not is_valid_example({"prompt": blank}, filter_field="prompt")
    for part in (think, answer, {"text": "bare"}, chunks):
        assert is_valid_example({"prompt": [{"role": "assistant", "content": [part]}]}, filter_field="prompt"), part


@pytest.mark.parametrize("part", [{"type": "text"}, {"type": "thinking"}], ids=["text", "thinking"])
def test_a_typed_part_with_no_text_field_is_blank_as_it_stands(part):
    """A ``Json`` column keeps a missing key missing, so such a part reaches the blank copy without its field."""
    turn = [{"role": "user", "content": [part]}]

    assert blank_conversation(turn) == turn
    assert not is_valid_example({"prompt": turn}, filter_field="prompt")


@pytest.mark.parametrize(
    ("part", "named"),
    [
        # Arrow gives every part of a column the union of the keys, so an image part holds a null ``text``.
        ({"type": "image", "image": "img0", "text": None, "thinking": None}, "image"),
        ({"type": "thinking", "thinking": [{"type": "image", "image": "img0"}]}, "thinking"),
        ({"type": "text", "text": 4}, "text"),
        ({"name": "lookup"}, None),
        ("bare string", "str"),
    ],
    ids=["padded-image", "image-in-thinking", "number-as-text", "no-text-field", "no-dict"],
)
def test_a_part_that_is_not_text_counts_as_content_and_is_not_blanked(part, named):
    """The refusal names the refused part of the content alone, by its own type."""
    turn = [{"role": "user", "content": [{"type": "text", "text": ""}, part]}]

    assert is_valid_example({"prompt": turn}, filter_field="prompt")
    refusal = rf"Only text content can be blanked, and parts of type \[{named!r}\] hold.*max_prompt_length"
    with pytest.raises(ValueError, match=refusal):
        blank_conversation(turn)


def test_map_and_filter_survives_all_rejected_writer_batch():
    """The first worker's first writer batch is entirely over-length; an all-None sentinel raises when the worker
    later writes real rows."""
    tokenizer = _WordTokenizer()
    processor = build_chat_row_processor(
        tokenizer, max_length=8, conversation_field="messages", eos_token_ids=resolve_eos_token_ids(tokenizer)
    )
    dataset = _chat_dataset(num_over_length=_NUM_REJECTED, num_valid=_NUM_VALID, over_words=32, valid_words=4)

    result = coordinated_map_and_filter(
        dataset,
        processor,
        remove_columns=["messages"],
        desc="regression tokenize",
        num_proc=2,
    )

    assert len(result) == _NUM_VALID
    for row in result.select(range(0, len(result), 100)):
        assert len(row["input_ids"]) == 4
        assert any(row["attention_mask"])


def test_tokenize_dataset_text_mode_survives_all_rejected_writer_batch():
    """The same writer-batch shape through the preprocessing text path, where build_text_row_processor rejects empty
    documents."""
    dataset = Dataset.from_dict({"text": [""] * _NUM_REJECTED + ["a few real words here"] * _NUM_VALID})
    config = PreprocessingConfig(model_name_or_path="fake/model", mode="text", max_length=16, num_proc=2)

    tokenized = tokenize_dataset(dataset, _WordTokenizer(), config)

    assert len(tokenized) == _NUM_VALID
    for row in tokenized.select(range(0, len(tokenized), 100)):
        assert row["input_ids"] and all(row["attention_mask"])


def test_tokenize_dataset_all_rejected_still_fails_loud():
    """A split whose every row is rejected raises and does not train on nothing."""
    dataset = Dataset.from_dict({"text": ["", "", ""]})
    config = PreprocessingConfig(model_name_or_path="fake/model", mode="text", max_length=16, num_proc=1)
    with pytest.raises(ValueError, match="Every example in the 'train' split was dropped"):
        tokenize_dataset(dataset, _WordTokenizer(), config)


def _sharding_tokenizer():
    backend = Tokenizer(WordLevel({"a": 0, "b": 1, "[UNK]": 2, "[EOS]": 3}, unk_token="[UNK]"))
    backend.pre_tokenizer = WhitespaceSplit()
    return TokenizersBackend(tokenizer_object=backend, eos_token="[EOS]")


@pytest.mark.parametrize(
    "model",
    [
        BPE(vocab={"x": 0, "[EOS]": 1}, merges=[], dropout=0.25),
        Unigram([("x", 0.0), ("[EOS]", -1.0)], unk_id=0, alpha=0.5, nbest_size=2),
    ],
)
def test_sampled_text_models_keep_the_original_worker_shards(model):
    tokenizer = TokenizersBackend(tokenizer_object=Tokenizer(model), eos_token="[EOS]")
    # HF copies the native tokenizer at construction; Unigram's on-the-fly sampling settings are not serialized.
    tokenizer.backend_tokenizer.model = model
    dataset = Dataset.from_dict({"body": ["x" * 20] * 16 + ["x"] * 48})
    assert byte_balanced_text_view(dataset, tokenizer, "body", True, 2) is dataset
    assert not can_batch_raw_text(dataset, tokenizer, "body")


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("kind", ["normalizer", "pre_tokenizer"])
def test_raw_text_keeps_python_tokenizer_callbacks_on_the_scalar_path(kind, nested):
    class Callback:
        def normalize(self, normalized):
            normalized.lowercase()

        def pre_tokenize(self, text):
            pass

    tokenizer = _sharding_tokenizer()
    module, component_type = (
        (normalizers, normalizers.Normalizer)
        if kind == "normalizer"
        else (pre_tokenizers, pre_tokenizers.PreTokenizer)
    )
    callback = component_type.custom(Callback())
    setattr(tokenizer.backend_tokenizer, kind, module.Sequence([callback]) if nested else callback)
    assert not can_batch_raw_text(Dataset.from_dict({"text": ["a", "b"]}), tokenizer, "text")


@pytest.mark.parametrize("native", [False, True])
def test_raw_text_preserves_encoder_methods_overridden_on_a_tokenizer_instance(monkeypatch, native):
    tokenizer = _sharding_tokenizer()
    instance, name = (tokenizer.backend_tokenizer, "encode_batch") if native else (tokenizer, "_encode_plus")
    monkeypatch.setattr(instance, name, getattr(instance, name))
    assert not can_batch_raw_text(Dataset.from_dict({"text": ["a", "b"]}), tokenizer, "text")


def test_raw_dataset_transform_observes_one_document_per_call():
    def transform(batch):
        if "text" in batch:
            words = batch["text"]
            batch["text"] = ["a" if len(words) == 1 else "b"] * len(words)
        return batch

    data = Dataset.from_dict({"text": ["a"] * 40}).with_transform(transform)
    config = PreprocessingConfig(model_name_or_path="local", mode="text", max_length=8, num_proc=1)
    rows = tokenize_dataset(data, _sharding_tokenizer(), config).with_format(None)[:]
    assert rows == {"input_ids": [[0, 3]] * 40, "attention_mask": [[1, 1]] * 40}


def test_raw_text_uses_the_custom_datasets_own_map(monkeypatch):
    dataset = Dataset.from_dict({"text": ["a " * 12] * 16 + ["a"] * 48})
    calls = []

    def map_with_substitution(self, function, *args, **kwargs):
        calls.append((self is dataset, kwargs.get("batched", False)))

        def substitute(row):
            return function({**row, "text": "b"})

        return Dataset.map(self, substitute, *args, **kwargs)

    monkeypatch.setattr(dataset, "map", MethodType(map_with_substitution, dataset))
    config = PreprocessingConfig(model_name_or_path="local", mode="text", max_length=16, num_proc=2)
    rows = tokenize_dataset(dataset, _sharding_tokenizer(), config).with_format(None)[:]
    assert calls == [(True, False)]
    assert rows == {"input_ids": [[1, 3]] * 64, "attention_mask": [[1, 1]] * 64}


def test_byte_balanced_map_keeps_order_positions_and_reuses_a_partial_cache(tmp_path):
    # The first chunk is a slice with nonzero Arrow offsets, the second starts at zero.
    left = pa.array(["unused", *(["é" * 20] * 16)], type=pa.large_string()).slice(1)
    right = pa.array(["a"] * 48, type=pa.large_string())
    dataset = Dataset(pa.table({"body": pa.chunked_array([left, right])}))
    view = byte_balanced_text_view(dataset, _sharding_tokenizer(), "body", True, 2)
    shards = [view.shard(2, index) for index in range(2)]
    assert [len(shard) for shard in shards] == [9, 55]
    assert all(type(shard) is Dataset for shard in shards)

    def record_index(row, index):
        return {"body": row["body"], "position": index}

    kwargs = {"with_indices": True, "num_proc": 2, "cache_file_name": str(tmp_path / "worker.arrow")}
    output = view.map(record_index, **kwargs)
    assert type(output) is Dataset and len(output.shard(2, 0)) == 32
    first, second = [Path(cache["filename"]) for cache in output.cache_files]
    cached_stat = first.stat()
    expected = output[:]
    del output
    second.unlink()
    replay = view.map(record_index, **kwargs)
    assert replay[:] == expected == {"body": list(dataset["body"]), "position": list(range(64))}
    assert first.stat().st_mtime_ns == cached_stat.st_mtime_ns and second.is_file()


def test_byte_balanced_tokenization_rekeys_equal_byte_boundaries_and_skips_nonstandard_inputs(tmp_path):
    tokenizer = _sharding_tokenizer()
    config = PreprocessingConfig(
        model_name_or_path="local-test", mode="text", text_field="body", max_length=4, num_proc=2
    )
    groups = [[" ".join([word] * 20)] * 16 + [None, ""] + [word] * 46 for word in ("a", "b")]
    Dataset.from_dict({"body": groups[0] + groups[1]}).save_to_disk(tmp_path / "corpus")
    source = Dataset.load_from_disk(tmp_path / "corpus")
    # The two contiguous selections share the source file, row count and UTF-8 lengths.
    for token_id in (0, 1):
        dataset = source.select(range(64 * token_id, 64 * (token_id + 1)))
        assert byte_balanced_text_view(dataset, tokenizer, "body", True, 2) is not dataset
        baked = tokenize_dataset(dataset, tokenizer, config)
        expected = [[token_id] * 3 + [3]] * 16 + [[token_id, 3]] * 46
        assert baked[:] == {"input_ids": expected, "attention_mask": [[1] * len(ids) for ids in expected]}
        assert baked.features.arrow_schema.field("input_ids").type == pa.list_(pa.int32())
        assert baked.features.arrow_schema.field("attention_mask").type == pa.list_(pa.int8())

    for unusual in (
        dataset.select([20, 0, 20, 1, 20]),
        dataset.with_format("numpy"),
        Dataset.from_dict({"body": ["", None] * 12}),
        Dataset.from_dict({"body": [5, 4, 3, 2]}),
        Dataset.from_dict({"body": ["x" * 500, "a", "a", "a", "a", "a"]}),
    ):
        assert byte_balanced_text_view(unusual, tokenizer, "body", True, 3) is unusual
    assert byte_balanced_text_view(dataset, tokenizer, "body", False, 2) is dataset
    assert byte_balanced_text_view(dataset, _WordTokenizer(), "body", True, 2) is dataset
    for indices, ids in (([20, 84, 20], [0, 1, 0]), ([84, 20, 84], [1, 0, 1])):
        baked = tokenize_dataset(source.select(indices), tokenizer, config)
        assert list(baked["input_ids"]) == [[value, 3] for value in ids]
    assert tokenize_dataset(dataset, tokenizer, replace(config, max_length=2))[0]["input_ids"] == [1, 3]
    tokenizer.backend_tokenizer.model = WordLevel({"b": 0, "a": 1, "[UNK]": 2, "[EOS]": 3}, unk_token="[UNK]")
    assert tokenize_dataset(dataset, tokenizer, config)[0]["input_ids"] == [0, 0, 0, 3]


@pytest.mark.parametrize(("eos_id", "id_type"), [(7, pa.int32()), (2**31, pa.int64())])
def test_raw_text_writer_preserves_token_width_and_binary_masks(eos_id, id_type):
    tokenizer = _WordTokenizer()
    tokenizer.eos_token_id = eos_id
    config = PreprocessingConfig(model_name_or_path="fake/model", mode="text", max_length=8, num_proc=1)
    dataset = Dataset.from_dict({"text": ["", "two words", " "], "labels": [1, 2, 3]})

    baked = tokenize_dataset(dataset, tokenizer, config)

    assert baked[:] == {"input_ids": [[2, 3, eos_id], [eos_id]], "attention_mask": [[1, 1, 1], [1]]}
    schema = baked.features.arrow_schema
    assert schema.field("input_ids").type == pa.list_(id_type)
    assert schema.field("attention_mask").type == pa.list_(pa.int8())


@pytest.mark.parametrize(
    ("append_eos", "expected"),
    [(False, [[2, 3], [2], [2, 3]]), (True, [[2, 0], [0], [2, 0], [2, 0]])],
)
def test_raw_text_filter_handles_empty_encodings_and_zero_token_ids(append_eos, expected):
    tokenizer = _WordTokenizer()
    tokenizer.eos_token_id = 0
    dataset = Dataset.from_dict({"body": ["a b c", None, "", " ", "x"]}).select([0, 1, 3, 2, 4, 0])
    config = PreprocessingConfig(
        model_name_or_path="fake/model",
        mode="text",
        text_field="body",
        max_length=2,
        append_eos=append_eos,
        num_proc=1,
    )

    baked = tokenize_dataset(dataset, tokenizer, config)

    assert baked[:] == {"input_ids": expected, "attention_mask": [[1] * len(ids) for ids in expected]}


@pytest.mark.parametrize("split_special", [False, True])
def test_raw_text_batch_reconciles_tokenizer_state_and_preserves_warnings(split_special):
    backend = Tokenizer(WordLevel({"a": 0, "[EOS]": 1, "[UNK]": 2}, unk_token="[UNK]"))
    backend.pre_tokenizer = WhitespaceSplit()
    tok = TokenizersBackend(
        tokenizer_object=backend, eos_token="[EOS]", split_special_tokens=split_special, model_max_length=2
    )
    tok.backend_tokenizer.enable_padding(length=6)
    tok.backend_tokenizer.enable_truncation(max_length=1)
    tok.backend_tokenizer.encode_special_tokens = not split_special
    oracle = deepcopy(tok)
    process = build_text_row_processor(tok, max_length=3, batched=True)
    documents = ["a [EOS] a", "é", " ", "a", "a"]

    # The first call reconciles mutable backend settings. The next uses the IDs-only native batch path.
    for _ in range(2):
        expected = [
            oracle(text, add_special_tokens=False, truncation=False)["input_ids"][:2] + [1] for text in documents
        ]
        assert process({"text": documents}) == {
            "input_ids": expected,
            "attention_mask": [[1] * len(row) for row in expected],
        }
        assert tok.backend_tokenizer.truncation is None and tok.backend_tokenizer.padding is None
        assert tok.backend_tokenizer.encode_special_tokens == split_special
        assert tok.deprecation_warnings == oracle.deprecation_warnings
        assert tok.deprecation_warnings["sequence-length-is-longer-than-the-specified-maximum"]
        tok.deprecation_warnings.clear()
        oracle.deprecation_warnings.clear()


def test_raw_text_batches_hf_documents_and_preserves_boundaries(monkeypatch):
    backend = Tokenizer(WordLevel({"a": 0, "b": 1, "[EOS]": 2, "[UNK]": 3}, unk_token="[UNK]"))
    backend.pre_tokenizer = WhitespaceSplit()
    tokenizer = TokenizersBackend(tokenizer_object=backend, eos_token="[EOS]")
    texts = [""] * 40 + ["a b a", " ", None, "a", "a [EOS]"] * 26
    source = Dataset.from_dict({"body": texts, "labels": [9] * len(texts)})
    source = source.select([*range(len(source)), 40])
    calls = []
    encode = Tokenizer.encode_batch_fast

    def checked_encode(self, documents, **kwargs):
        assert isinstance(documents, list) and all(isinstance(text, str) and text for text in documents)
        calls.append(len(documents))
        return encode(self, documents, **kwargs)

    monkeypatch.setattr(Tokenizer, "encode_batch_fast", checked_encode)
    # Run both configurations against the same map cache. The second must encode again with its own cap and EOS.
    for pack, append_eos, group in (
        (False, True, [[0, 2], [2], [0, 2], [0, 2]]),
        (True, False, [[0, 1, 0], [0], [0, 2]]),
    ):
        calls.clear()
        config = PreprocessingConfig(
            model_name_or_path="local-test",
            mode="text",
            text_field="body",
            max_length=2,
            pack_sequences=pack,
            append_eos=append_eos,
            num_proc=1,
        )
        baked = tokenize_dataset(source, tokenizer, config)
        expected = group * 26 + [group[0]]
        assert baked[:] == {"input_ids": expected, "attention_mask": [[1] * len(ids) for ids in expected]}
        assert 1 < len(calls) < sum(calls)
        assert sum(calls) == 4 * 26 + 1


def test_arrow_batch_shares_offsets_and_keeps_rejections_and_wide_ids(monkeypatch):
    backend = Tokenizer(WordLevel({"a": 0, "[EOS]": 1, "[UNK]": 2}, unk_token="[UNK]"))
    tok = TokenizersBackend(tokenizer_object=backend, eos_token="[EOS]")
    process = build_text_row_processor(tok, max_length=2, batched=True, arrow_batch=True)
    table = process({"text": ["a", None, "", "a"]})
    assert isinstance(table, pa.Table)
    ids, masks = (column.chunk(0) for column in table.columns)
    assert ids.to_pylist() == [[0, 1], [0], [0], [0, 1]]
    assert masks.to_pylist() == [[1, 1], [0], [0], [1, 1]]
    assert ids.buffers()[1].address == masks.buffers()[1].address
    assert process({"text": [None, ""]}).to_pydict() == {"input_ids": [[0], [0]], "attention_mask": [[0], [0]]}

    # A rare unsigned native ID beyond HF's usual int32 column is inferred as int64 by its writer.
    monkeypatch.setattr(text_rows, "_raw_batch_ids", lambda tokenizer, documents: [[2**31] for _ in documents])
    wide = Dataset.from_dict({"text": ["a", ""]}).map(process, batched=True, remove_columns=["text"])
    assert wide.features["input_ids"] == List(Value("int64"))
    assert wide[:] == {"input_ids": [[2**31, 1], [0]], "attention_mask": [[1, 1], [0]]}


@pytest.mark.parametrize("fallback", ["source-types", "no-eos", "custom-tokenizer", "input-mode-hook"])
def test_arrow_batch_preserves_ordinary_writer_inference(monkeypatch, fallback):
    class CustomTokenizer(TokenizersBackend):
        pass

    backend = Tokenizer(WordLevel({"a": 0, "[EOS]": 1, "[UNK]": 2}, unk_token="[UNK]"))
    backend.pre_tokenizer = WhitespaceSplit()
    tokenizer_type = CustomTokenizer if fallback == "custom-tokenizer" else TokenizersBackend
    tok = tokenizer_type(tokenizer_object=backend, eos_token="[EOS]")
    if fallback == "input-mode-hook":
        tok._switch_to_input_mode = lambda: None
    source = {"text": ["", "a", " ", None]}
    features = {"text": Value("string")}
    if fallback == "source-types":
        source.update(input_ids=[[9]] * 4, attention_mask=[[1]] * 4)
        features.update(input_ids=List(Value("int64")), attention_mask=List(Value("int32")))
    dataset = Dataset.from_dict(source, features=Features(features))
    config = PreprocessingConfig(
        model_name_or_path="local-test", mode="text", max_length=2, append_eos=fallback != "no-eos", num_proc=1
    )

    def unexpected_table(*args, **kwargs):
        pytest.fail("this input needs the ordinary dataset writer")

    monkeypatch.setattr(text_rows, "_raw_text_table", unexpected_table)
    result = tokenize_dataset(dataset, tok, config)
    expected = [[0]] if fallback == "no-eos" else [[0, 1], [1]]
    assert result[:] == {"input_ids": expected, "attention_mask": [[1] * len(row) for row in expected]}
    if fallback == "source-types":
        assert result.features["input_ids"] == features["input_ids"]
        assert result.features["attention_mask"] == features["attention_mask"]
    if fallback == "no-eos":
        # An entirely empty first batch infers list<null>. HF rejects a later nonempty sequence.
        with pytest.raises(TypeError, match="cast array of type int64 to null"):
            tokenize_dataset(Dataset.from_dict({"text": [" "] * 32 + ["a"]}), tok, config)


def test_byte_balanced_plain_dataset_keeps_direct_arrow_writer(monkeypatch):
    backend = Tokenizer(WordLevel({"a": 0, "[EOS]": 1, "[UNK]": 2}, unk_token="[UNK]"))
    backend.pre_tokenizer = WhitespaceSplit()
    tokenizer = TokenizersBackend(tokenizer_object=backend, eos_token="[EOS]")
    source = Dataset.from_dict({"text": ["a a a a"] * 32 + ["a"] * 32})
    config = PreprocessingConfig(model_name_or_path="local-test", mode="text", num_proc=2)

    def check_map(dataset, map_fn, **kwargs):
        assert len(dataset.shard(2, 0)) != len(dataset.shard(2, 1))
        batch = map_fn({"text": ["a", None]})
        assert isinstance(batch, pa.Table)
        ids, masks = (column.chunk(0) for column in batch.columns)
        assert ids.buffers()[1].address == masks.buffers()[1].address
        return coordinated_map(dataset, map_fn, **kwargs)

    monkeypatch.setattr("halo.data.preprocessed.tokenization.coordinated_map", check_map)
    result = tokenize_dataset(source, tokenizer, config)
    expected = [[0, 0, 0, 0, 1]] * 32 + [[0, 1]] * 32
    assert result[:] == {"input_ids": expected, "attention_mask": [[1] * len(row) for row in expected]}


def test_arrow_batch_reuses_both_worker_shards_after_a_cold_map(tmp_path):
    backend = Tokenizer(WordLevel({"a": 0, "[EOS]": 1, "[UNK]": 2}, unk_token="[UNK]"))
    tok = TokenizersBackend(tokenizer_object=backend, eos_token="[EOS]")
    config = PreprocessingConfig(model_name_or_path="local-test", mode="text", num_proc=2)
    dataset = Dataset.from_dict({"text": [""] * 40 + ["a"] * 40})
    cold = tokenize_dataset(dataset, tok, config)
    # Filtering selects only the valid second shard. The tokenizing map still wrote both files.
    shards = {path: path.stat().st_mtime_ns for path in (tmp_path / "hf_datasets").glob("*_of_00002.arrow")}
    assert len(shards) == 2
    warm = tokenize_dataset(dataset, tok, config)
    assert all(path.stat().st_mtime_ns == modified for path, modified in shards.items())
    assert cold.cache_files == warm.cache_files
    assert cold._halo_cache_key == warm._halo_cache_key and cold._fingerprint == warm._fingerprint
    assert cold[:] == warm[:] == {"input_ids": [[0, 1]] * 40, "attention_mask": [[1, 1]] * 40}


def test_map_and_filter_survives_all_rejected_string_writer_batch():
    """A string prompt column: None rows infer a null column and crash the cast, and the filter must drop the blank
    rows."""

    def process_prompt_row(row):
        if len(row["text"].split()) > 8:
            return {"prompt": "", "answer": ""}  # the scripts' rejection sentinel
        return {"prompt": row["text"], "answer": "42"}

    dataset = Dataset.from_dict({"text": [" ".join(["w"] * 32)] * _NUM_REJECTED + ["short prompt"] * _NUM_VALID})

    result = coordinated_map_and_filter(
        dataset,
        process_prompt_row,
        filter_field="prompt",
        remove_columns=["text"],
        desc="regression string sentinel",
        num_proc=2,
    )

    assert len(result) == _NUM_VALID
    assert pa.types.is_string(result.data.schema.field("prompt").type)
    for row in result.select(range(0, len(result), 100)):
        assert row["prompt"] == "short prompt"


def test_map_and_filter_survives_all_rejected_conversation_writer_batch():
    """A message-list column: the sentinel keeps every key of the rejected messages, so later real batches cast
    cleanly."""

    def process_conversation_row(row):
        messages = [{"role": "user", "content": row["text"], "name": "asker"}]
        if len(row["text"].split()) > 8:
            return {"prompt": blank_conversation(messages), "answer": row["answer"]}
        return {"prompt": messages, "answer": row["answer"]}

    dataset = Dataset.from_dict(
        {
            "text": [" ".join(["w"] * 32)] * _NUM_REJECTED + ["short prompt"] * _NUM_VALID,
            "answer": ["a"] * (2 * _HALF),
        }
    )

    result = coordinated_map_and_filter(
        dataset,
        process_conversation_row,
        filter_field="prompt",
        remove_columns=["text"],
        desc="regression conversation sentinel",
        num_proc=2,
    )

    assert len(result) == _NUM_VALID
    prompt_type = result.data.schema.field("prompt").type
    assert pa.types.is_list(prompt_type) or pa.types.is_large_list(prompt_type)
    assert pa.types.is_struct(prompt_type.value_type), (
        f"prompt element type inferred as {prompt_type.value_type} — the sentinel is not type-stable"
    )
    for row in result.select(range(0, len(result), 100)):
        assert row["prompt"] == [{"role": "user", "content": "short prompt", "name": "asker"}]
        assert row["answer"] == "a"


def _text_content(text: str) -> str:
    return text


def _parts_content(text: str) -> list[dict[str, str]]:
    return [{"type": "text", "text": text}]


@pytest.mark.parametrize("content", [_text_content, _parts_content], ids=["string-content", "text-parts-content"])
def test_rlvr_rows_survive_an_all_rejected_writer_batch(content):
    """An over-budget row's empty conversation infers ``list<null>`` and the real structs after it fail the cast.
    The blanked conversation keeps the struct, text parts staying parts, and the blank prompt drops the row."""
    args = OnlineGRPOScriptArguments(dataset="org/rlvr", prompt_field="messages", max_prompt_length=8)
    long_turn = [{"role": "user", "content": content(" ".join(["w"] * 32))}]
    short_turn = [{"role": "user", "content": content("short prompt")}]
    dataset = Dataset.from_dict(
        {
            "messages": [long_turn] * _NUM_REJECTED + [short_turn] * _NUM_VALID,
            "answer": [str(i) for i in range(2 * _HALF)],
        }
    )

    result = coordinated_map_and_filter(
        dataset,
        build_rlvr_row_fn(args, _WordTokenizer()),
        filter_field="prompt",
        remove_columns=["messages"],
        desc="regression rlvr sentinel",
        num_proc=2,
    )

    assert len(result) == _NUM_VALID
    conversation_type = result.data.schema.field("conversation").type
    assert pa.types.is_struct(conversation_type.value_type), (
        f"conversation element type inferred as {conversation_type.value_type} — the sentinel is not type-stable"
    )
    for offset in range(0, len(result), 100):
        row = result[offset]
        assert row["prompt"] == "short prompt"
        assert row["conversation"] == short_turn
        assert row["answer"] == str(_NUM_REJECTED + offset)


def test_tokenize_vlm_dataset_survives_all_rejected_writer_batch():
    """Without the pinned output features the writer infers null columns and crashes casting the later real batch,
    like the text path."""
    empty_row = {"conversation": []}
    good_row = {
        "conversation": [
            {"role": "user", "content": "hi there"},
            {"role": "assistant", "content": "ok"},
        ]
    }
    dataset = Dataset.from_list([empty_row] * _NUM_REJECTED + [good_row] * _NUM_VALID)
    config = PreprocessingConfig(
        model_name_or_path="fake/vlm",
        max_length=64,
        conversation_field="conversation",
        is_vlm=True,
        num_proc=2,
    )

    tokenized = tokenize_vlm_dataset(
        dataset, FakeVLMProcessorBase(), config, split_name="train", eos_token_ids=frozenset()
    )

    assert len(tokenized) == _NUM_VALID
    for row in tokenized.select(range(0, len(tokenized), 100)):
        assert len(row["input_ids"]) > 0
        assert row["pixel_values"] is None  # text-only rows keep nullable vision columns
    # The pinned schema decides the Arrow types; batch inference would call pixel_values null here.
    assert not pa.types.is_null(tokenized.data.schema.field("pixel_values").type)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
