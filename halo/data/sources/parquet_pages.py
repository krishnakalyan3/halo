"""Decode independent V1 Parquet page groups with Arrow's ordinary CPU decoder."""

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from struct import unpack_from

import pyarrow as pa
import pyarrow.parquet as pq

from halo.data.sources.parquet_metadata import footer, read_page_details


class UnsupportedPages(ValueError):
    """The packaged Parquet reader should read this file instead."""


class SourceChanged(OSError):
    """Restart source resolution before publishing a cache for a different input."""


_ENCODINGS = {"PLAIN": 0, "PLAIN_DICTIONARY": 2, "RLE": 3, "BIT_PACKED": 4, "RLE_DICTIONARY": 8}


def file_identity(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def check_source(path, identity):
    try:
        actual = file_identity(os.stat(path))
    except OSError as error:
        raise SourceChanged(str(path)) from error
    if actual != identity:
        raise SourceChanged(str(path))


@dataclass(frozen=True)
class Page:
    start: int
    end: int
    raw_size: int  # Includes the original compact page header.
    rows: int
    body: int
    encoding: int | None
    dictionary_entries: int | None


@dataclass(frozen=True)
class Piece:
    column: int
    field: pa.Field
    dictionary: Page | None
    pages: list[Page]
    encodings: tuple[int, ...]


class ColumnHeader:
    """Read a compact page header from a buffered file without crossing its column."""

    def __init__(self, stream, pos, end):
        self.stream = stream
        self.end = end
        stream.seek(pos)

    def read(self, size):
        if size > self.end - self.stream.tell():
            raise UnsupportedPages("Header crosses column boundary")
        return self.stream.read(size)


def _plan(stream, parquet, size, footer_start, workers, budget):
    schema = parquet.schema_arrow
    meta = parquet.metadata
    if (
        not 0 < len(schema) <= 64
        or meta.num_columns != len(schema)
        or len(set(schema.names)) != len(schema)
        or meta.num_row_groups != 1
        or meta.num_rows < 1
    ):
        raise UnsupportedPages("Expected one nonempty row group with flat columns")
    group = meta.row_group(0)
    if group.total_byte_size > min(budget // 2, 1 << 30) or size > min(budget // 2, 1 << 30):
        raise UnsupportedPages("Input exceeds the available memory budget")
    target = max(1, group.total_byte_size // (2 * workers))
    result = []
    page_count = 0
    for i, field in enumerate(schema):
        leaf, col = parquet.schema.column(i), group.column(i)
        if (
            not pa.types.is_string(field.type)
            or leaf.physical_type != "BYTE_ARRAY"
            or leaf.logical_type.type != "STRING"
            or leaf.max_repetition_level
            or leaf.max_definition_level != int(field.nullable)
            or leaf.path != field.name
            or col.compression != "SNAPPY"
            or col.file_path
            or col.num_values != group.num_rows
            or not set(col.encodings) <= _ENCODINGS.keys()
        ):
            raise UnsupportedPages("Expected an ordinary flat UTF-8 Snappy column")
        codes = tuple(_ENCODINGS[e] for e in col.encodings)
        pos = col.dictionary_page_offset if col.has_dictionary_page else col.data_page_offset
        stop = pos + col.total_compressed_size
        if not 4 <= pos < stop <= footer_start:
            raise UnsupportedPages("Column extent is outside its source")
        dictionary = None
        parts = []
        pending = []
        part_bytes = total_bytes = rows = 0
        while pos < stop:
            details = read_page_details(ColumnHeader(stream, pos, stop))
            count = details.data_values
            kind, raw, packed = (details.header[k] for k in (1, 2, 3))
            body = stream.tell()
            end = body + packed
            page_count += 1
            if min(raw, packed) < 0 or end > stop or end <= pos or page_count > 65536:
                raise UnsupportedPages("Invalid or excessive page extent")
            encoding = details.dictionary_encoding if kind == 2 else details.data_encoding
            page = Page(pos, end, body - pos + raw, count or 0, body, encoding, details.dictionary_values)
            if kind == 2 and pos == col.dictionary_page_offset and dictionary is None and not rows:
                dictionary = page
            elif kind == 0 and count and count > 0 and (rows or pos == col.data_page_offset):
                if pending and part_bytes >= target:
                    parts.append(pending)
                    pending, part_bytes = [], 0
                pending.append(page)
                rows += count
                part_bytes += page.raw_size
            else:
                raise UnsupportedPages("Expected V1 data pages and an optional initial dictionary")
            total_bytes += page.raw_size
            pos = end
        if (
            rows != group.num_rows
            or total_bytes != col.total_uncompressed_size
            or bool(dictionary) != col.has_dictionary_page
        ):
            raise UnsupportedPages("Column page metadata disagree")
        parts.append(pending)
        result.extend(Piece(i, field, dictionary, pages, codes) for pages in parts)
    if len(result) < 2:
        raise UnsupportedPages("Insufficient independent page groups")
    return result


def _dictionary_maximum(fd, page, budget):
    raw = page.raw_size - (page.body - page.start)
    count = page.dictionary_entries
    if (
        page.encoding != 0
        or count is None
        or count < 0
        or 4 * count > raw
        or max(raw, page.end - page.body) > min(16 << 20, budget // 16)
    ):
        raise UnsupportedPages("Unsupported or oversized PLAIN string dictionary")
    decoded = pa.Codec("snappy").decompress(_read_span(fd, page.body, page.end), raw)
    position = maximum = 0
    for _ in range(count):
        if position + 4 > raw:
            raise UnsupportedPages("Missing dictionary string length")
        length = unpack_from("<I", decoded, position)[0]
        position += 4 + length
        if position > raw:
            raise UnsupportedPages("Dictionary value crosses page boundary")
        maximum = max(maximum, length)
    if position != raw:
        raise UnsupportedPages("Unexpected dictionary bytes")
    return maximum


def _check_memory(stream, pieces, workers, budget, size):
    # Dictionary indices may expand into repeated, very long strings. Bound that output and the
    # writer's later combine_chunks allocation before constructing any worker or decoded array.
    maxima = {}
    outputs = {}
    scratch = []
    for piece in pieces:
        dictionary, pages = piece.dictionary, piece.pages
        rows = sum(p.rows for p in pages)
        output = (rows + 1) * 4 + (rows + 7) // 8 + 128
        for page in pages:
            if page.encoding == 0:
                output += page.raw_size
            elif page.encoding in (2, 8) and dictionary:
                if piece.column not in maxima:
                    maxima[piece.column] = _dictionary_maximum(stream.fileno(), dictionary, budget)
                output += page.rows * maxima[piece.column]
            else:
                raise UnsupportedPages("Unbounded string encoding")
        outputs[piece.column] = outputs.get(piece.column, 0) + output
        packed = pages[-1].end - pages[0].start + (dictionary.end - dictionary.start if dictionary else 0)
        scratch.append(
            2 * (packed + (dictionary.raw_size if dictionary else 0) + max(p.raw_size for p in pages) + (1 << 20))
        )
    if (
        max(outputs.values()) >= 2**31
        or size + sum(sorted(scratch, reverse=True)[:workers]) + 3 * sum(outputs.values()) > budget
    ):
        raise UnsupportedPages("Decoded arrays, active workers and Arrow writer exceed the memory budget")


def _read_span(fd, start, end):
    data = os.pread(fd, end - start, start)
    if len(data) != end - start:
        raise SourceChanged("Parquet input shortened during read")
    return data


def _decode(fd, piece, created_by, version):
    pages = piece.pages
    dictionary = piece.dictionary
    packed = b"".join(
        (
            b"PAR1",
            _read_span(fd, dictionary.start, dictionary.end) if dictionary else b"",
            _read_span(fd, pages[0].start, pages[-1].end),
            footer(piece.field, dictionary, pages, piece.encodings, created_by, version),
        )
    )
    with pq.ParquetFile(pa.BufferReader(packed)) as fragment:
        return fragment.read(use_threads=False).column(0)


def read_pages(path, identity, workers, budget):
    """All source reads use one open file descriptor, including native Arrow footer discovery."""
    with open(path, "rb") as stream:
        if file_identity(os.fstat(stream.fileno())) != identity:
            raise SourceChanged(str(path))
        stream.seek(-8, os.SEEK_END)
        trailer = stream.read(8)
        footer_size = int.from_bytes(trailer[:4], "little")
        if trailer[4:] != b"PAR1" or not 0 < footer_size <= min(16 << 20, budget // 16, identity[2] - 12):
            raise UnsupportedPages("Expected bounded plaintext Parquet metadata")
        with pq.ParquetFile(stream) as parquet:
            pieces = _plan(stream, parquet, identity[2], identity[2] - 8 - footer_size, workers, budget)
            schema = parquet.schema_arrow
            created_by = parquet.metadata.created_by
            version = 1 if parquet.metadata.format_version == "1.0" else 2
            total_rows = parquet.metadata.num_rows
            # The complete output and transient Arrow writer copy must fit before workers start.
            _check_memory(stream, pieces, workers, budget, identity[2])
            with ThreadPoolExecutor(max_workers=min(workers, len(pieces))) as pool:
                arrays = list(pool.map(lambda piece: _decode(stream.fileno(), piece, created_by, version), pieces))
            check_source(path, identity)
    columns = [[] for _ in schema]
    for piece, array in zip(pieces, arrays, strict=True):
        columns[piece.column].extend(array.chunks)
    table = pa.Table.from_arrays(
        [pa.chunked_array(chunks, field.type) for field, chunks in zip(schema, columns, strict=True)], schema=schema
    )
    if len(table) != total_rows:
        raise UnsupportedPages("Decoded row totals disagree")
    return table
