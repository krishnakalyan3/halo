"""A native whole-pretoken vocabulary lookup for the pinned HF Split + ByteLevel BPE implementation."""

import ctypes
import inspect
import json
import os
import re
from array import array
from itertools import chain
from pathlib import Path
from types import FunctionType, GetSetDescriptorType, MethodDescriptorType, WrapperDescriptorType

import numpy as np
import tokenizers
import transformers
from tokenizers import AddedToken, Encoding, Tokenizer, models, pre_tokenizers, processors
from transformers import TokenizersBackend

_SIZE = ctypes.c_size_t
_ID = ctypes.c_uint32
_SIZES = ctypes.POINTER(_SIZE)
_IDS = ctypes.POINTER(_ID)
_STRINGS = ctypes.POINTER(ctypes.c_char_p)
_HANDLE = ctypes.c_void_p
_SURROGATE = re.compile(r"[\ud800-\udfff]")

# A Python override of one of these public operations must receive exactly the same calls as the ordinary encoder.
# Checking both the descriptor kind and its owning class also works when the override predates the first Halo import.
_NATIVE_METHODS = ("encode_batch_fast", "get_vocab", "get_vocab_size", "get_added_tokens_decoder")
_NATIVE_PROPERTIES = (
    "model",
    "normalizer",
    "pre_tokenizer",
    "post_processor",
    "padding",
    "truncation",
    "encode_special_tokens",
)


def _original_descriptor(owner: type, name: str, kind: type, defining_class: type | None = None) -> bool:
    descriptor = inspect.getattr_static(owner, name, None)
    return (
        type(descriptor) is kind
        and descriptor.__objclass__ is (defining_class or owner)
        and descriptor.__name__ == name
    )


def _wrapper_method_is_original(attribute: str, module: str, qualname: str) -> bool:
    descriptor = inspect.getattr_static(TokenizersBackend, attribute, None)
    function = descriptor.fget if isinstance(descriptor, property) else descriptor
    return (
        type(function) is FunctionType
        and function.__module__ == module
        and function.__code__.co_qualname == qualname
        and Path(function.__code__.co_filename).name == module.rsplit(".", 1)[-1] + ".py"
    )


def has_native_encoder_methods() -> bool:
    return (
        all(_original_descriptor(Tokenizer, name, MethodDescriptorType) for name in _NATIVE_METHODS)
        and all(_original_descriptor(Tokenizer, name, GetSetDescriptorType) for name in _NATIVE_PROPERTIES)
        and _original_descriptor(Encoding, "ids", GetSetDescriptorType)
        and all(_original_descriptor(models.BPE, name, GetSetDescriptorType) for name in ("dropout", "ignore_merges"))
        and _original_descriptor(
            pre_tokenizers.Sequence, "__getstate__", MethodDescriptorType, pre_tokenizers.PreTokenizer
        )
        and _original_descriptor(pre_tokenizers.Sequence, "__getitem__", WrapperDescriptorType)
        and all(_original_descriptor(AddedToken, name, GetSetDescriptorType) for name in ("normalized", "content"))
        and _wrapper_method_is_original(
            "backend_tokenizer", "transformers.tokenization_utils_tokenizers", "TokenizersBackend.backend_tokenizer"
        )
        and _wrapper_method_is_original(
            "_eventual_warn_about_too_long_sequence",
            "transformers.tokenization_utils_base",
            "PreTrainedTokenizerBase._eventual_warn_about_too_long_sequence",
        )
    )


def _plain_tokenizer_state(tokenizer: TokenizersBackend) -> bool:
    """Keep Python callable hooks, custom containers and mutable user objects on their public HF path."""
    if (
        type(tokenizer) is not TokenizersBackend
        or hasattr(tokenizer, "_switch_to_input_mode")
        or type(tokenizer.model_max_length) is not int
    ):
        return False
    backend = tokenizer.backend_tokenizer
    if type(backend) is not Tokenizer or vars(backend):
        return False
    pending = [vars(tokenizer)]
    visited = set()
    while pending:
        value = pending.pop()
        if value is backend or type(value) in (str, bytes, int, bool, float, type(None), AddedToken):
            continue
        if type(value) not in (dict, list, tuple):
            return False
        if id(value) in visited:
            continue
        visited.add(id(value))
        if type(value) is dict:
            pending.extend(value.keys())
            pending.extend(value.values())
        else:
            pending.extend(value)
    return True


def encoder_settings(tokenizer: TokenizersBackend) -> tuple[str, list[str]] | None:
    """Return the exact regex and unnormalized added literals for a deterministic, ID-only equivalent encoder."""
    if (
        tokenizers.__version__ != "0.23.3"
        or transformers.__version__ != "5.26.0"
        or not has_native_encoder_methods()
        or not _plain_tokenizer_state(tokenizer)
    ):
        return None
    backend = tokenizer.backend_tokenizer
    if (
        backend.normalizer is not None
        or backend.truncation is not None
        or backend.padding is not None
        or backend.encode_special_tokens
        or tokenizer.split_special_tokens
    ):
        return None
    model = backend.model
    if type(model) is not models.BPE or model.dropout is not None or not model.ignore_merges:
        return None
    splitter = backend.pre_tokenizer
    if type(splitter) is not pre_tokenizers.Sequence:
        return None
    try:
        components = json.loads(splitter.__getstate__())["pretokenizers"]
    except Exception:
        # The public Tokenizers API raises a bare Exception when a sequence contains a Python pretokenizer.
        return None
    if (
        len(components) != 2
        or type(splitter[0]) is not pre_tokenizers.Split
        or type(splitter[1]) is not pre_tokenizers.ByteLevel
    ):
        return None
    split, bytelevel = components
    if split["behavior"] != "Isolated" or split["invert"] or "Regex" not in split["pattern"]:
        return None
    if bytelevel["add_prefix_space"] or bytelevel["use_regex"]:
        return None
    postprocessor = backend.post_processor
    if postprocessor is not None and type(postprocessor) is not processors.ByteLevel:
        return None
    added = backend.get_added_tokens_decoder().values()
    if any(token.normalized or not token.content for token in added):
        return None
    return split["pattern"]["Regex"], [token.content for token in added]


def _load_library(path: Path):
    library = ctypes.CDLL(str(path))
    signatures = {
        "split_version": ([], ctypes.c_char_p),
        "make_plan": ([ctypes.c_char_p, _SIZE, _STRINGS, _SIZES, _IDS, _SIZE], _HANDLE),
        "free_plan": ([_HANDLE], None),
        "scan": ([_HANDLE, _STRINGS, _SIZES, _SIZE], ctypes.c_int),
        "missing_count": ([_HANDLE], _SIZE),
        "missing_buffer": ([_HANDLE], _HANDLE),
        "missing_offsets": ([_HANDLE], _SIZES),
        "finish": ([_HANDLE, _IDS, _SIZE, _SIZES, _SIZE], ctypes.c_int),
        "output_ids": ([_HANDLE], _IDS),
        "output_ends": ([_HANDLE], _SIZES),
    }
    for name, (arguments, result) in signatures.items():
        function = getattr(library, name)
        function.argtypes = arguments
        function.restype = result
    if library.split_version() != b"6.9.10":
        raise ValueError("Unexpected Oniguruma version")
    return library


class WorkerTextEncoder:
    """Own the immutable lookup tables and writable native buffers for one freshly deserialized map task."""

    def __init__(self, tokenizer, library: Path, settings: tuple[str, list[str]], max_batch_chars: int):
        pattern, literals = settings
        self.pid = os.getpid()
        self.max_batch_chars = max_batch_chars
        self.literal = re.compile("|".join(map(re.escape, literals))) if literals else None
        self.library = _load_library(library)
        backend = tokenizer.backend_tokenizer
        # Missing words have already been split and byte-spelled. Only the original model handles their BPE merges.
        self.model_encoder = Tokenizer(backend.model)
        vocabulary = backend.get_vocab(with_added_tokens=False)
        words = [word.encode() for word in vocabulary]
        count = len(words)
        encoded_pattern = pattern.encode()
        self.handle = self.library.make_plan(
            encoded_pattern,
            len(encoded_pattern),
            (ctypes.c_char_p * count)(*words),
            (_SIZE * count)(*(len(word) for word in words)),
            (_ID * count)(*vocabulary.values()),
            count,
        )
        if not self.handle:
            raise ValueError("Native splitter declined the model or regex")

    def close(self) -> None:
        if self.handle:
            self.library.free_plan(self.handle)
            self.handle = None

    def _finish_missing(self, missing_count: int) -> bool:
        if not missing_count:
            return self.library.finish(self.handle, None, 0, None, 0) == 0
        ends = self.library.missing_offsets(self.handle)
        data = ctypes.string_at(self.library.missing_buffer(self.handle), ends[missing_count - 1])
        words = []
        start = 0
        for index in range(missing_count):
            end = ends[index]
            words.append(data[start:end].decode())
            start = end
        encodings = self.model_encoder.encode_batch_fast(words, add_special_tokens=False)
        rows = [encoding.ids for encoding in encodings]
        ids = array("I", chain.from_iterable(rows))
        output_ends = np.cumsum([len(row) for row in rows], dtype=np.uintp)
        return (
            self.library.finish(
                self.handle,
                ctypes.cast(ids.buffer_info()[0], _IDS),
                len(ids),
                output_ends.ctypes.data_as(_SIZES),
                missing_count,
            )
            == 0
        )

    def try_encode(self, documents: list[str]) -> list[list[int]] | None:
        """Return owned Python IDs, or defer the complete unmodified batch to Halo's ordinary HF encoder."""
        try:
            return self._encode(documents)
        except (MemoryError, OverflowError, ValueError, RuntimeError):
            # Release speculative buffers before retrying the full batch through the public encoder.
            self.close()
            return None

    def _encode(self, documents: list[str]) -> list[list[int]] | None:
        if not self.handle or self.pid != os.getpid():
            return None
        if not has_native_encoder_methods():
            self.close()
            return None
        characters = 0
        for document in documents:
            if type(document) is not str:
                return None
            characters += len(document)
            if (
                characters > self.max_batch_chars
                or _SURROGATE.search(document)
                or (self.literal and self.literal.search(document))
            ):
                return None
        if not documents:
            return []
        encoded = [document.encode() for document in documents]
        count = len(encoded)
        if self.library.scan(
            self.handle, (ctypes.c_char_p * count)(*encoded), (_SIZE * count)(*(len(doc) for doc in encoded)), count
        ):
            return None
        if not self._finish_missing(self.library.missing_count(self.handle)):
            return None
        ends = self.library.output_ends(self.handle)
        total = ends[count - 1]
        if not total:
            return [[] for _ in documents]
        flat_ids = np.ctypeslib.as_array(self.library.output_ids(self.handle), shape=(total,))
        rows = []
        start = 0
        for index in range(count):
            end = ends[index]
            rows.append(flat_ids[start:end].tolist())
            start = end
        return rows
