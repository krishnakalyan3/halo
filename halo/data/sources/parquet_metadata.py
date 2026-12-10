"""Read V1 page headers and emit one flat UTF-8 column's footer using the Thrift compact protocol.

Consumed input is bounded. The ordinary Parquet reader handles layouts outside this subset.
Raw data, dictionary entries, repetition/definition levels and checksums are decoded by PyArrow.
"""

from struct import pack
from typing import NamedTuple


class UnsupportedHeader(ValueError):
    """Use the ordinary reader for a page header outside this subset."""


# Wire tags from the Apache Thrift compact protocol (not the Thrift TType values).
TRUE, FALSE, BYTE, I16, I32, I64, DOUBLE, BINARY, LIST, STRUCT = 1, 2, 3, 4, 5, 6, 7, 8, 9, 12


class _Reader:
    def __init__(self, source):
        self.source = source
        self.remaining = 1 << 20

    def take(self, count):
        if not 0 <= count <= self.remaining:
            raise UnsupportedHeader("Page header exceeds the size limit")
        data = self.source.read(count)
        if len(data) != count:
            raise UnsupportedHeader("Incomplete page header")
        self.remaining -= count
        return data

    def uint(self, width):
        value = 0
        for shift in range(0, width, 7):
            byte = self.take(1)[0]
            value |= (byte & 127) << shift
            if not byte & 128 and value.bit_length() <= width:
                return value
        raise UnsupportedHeader("Invalid compact integer")

    def sint(self, width):
        value = self.uint(width)
        return (value >> 1) ^ -(value & 1)

    def fields(self):
        previous = 0
        for _ in range(128):
            tag = self.take(1)[0]
            if tag == 0:
                return
            delta, kind = tag >> 4, tag & 15
            field = previous + delta if delta else self.sint(16)
            yield field, kind
            previous = field
        raise UnsupportedHeader("Too many fields in page metadata")

    def skip(self, kind, depth=0):
        if depth >= 12:
            raise UnsupportedHeader("Page metadata is too deeply nested")
        if kind in (TRUE, FALSE):
            return  # The field header contains the boolean value.
        if kind in (I16, I32, I64):
            self.uint({I16: 16, I32: 32, I64: 64}[kind])
        elif kind == BYTE:
            self.take(1)
        elif kind == DOUBLE:
            self.take(8)
        elif kind == BINARY:
            self.take(self.uint(32))
        elif kind == STRUCT:
            for _, field_kind in self.fields():
                self.skip(field_kind, depth + 1)
        else:
            raise UnsupportedHeader("Unknown or compound page-header field")


class PageDetails(NamedTuple):
    header: dict[int, int]
    data_values: int | None
    data_encoding: int | None
    dictionary_values: int | None
    dictionary_encoding: int | None


def _integers(reader, fields):
    result = {}
    for field, kind in reader.fields():
        if field in fields and kind == I32:
            if field in result:
                raise UnsupportedHeader("Repeated page metadata field")
            result[field] = reader.sint(32)
        else:
            reader.skip(kind)
    return result


def read_page_details(source):
    reader = _Reader(source)
    header = {}
    sections = {}
    for field, kind in reader.fields():
        if field in (1, 2, 3, 4) and kind == I32:
            if field in header:
                raise UnsupportedHeader("Repeated page metadata field")
            header[field] = reader.sint(32)
        elif field in (5, 7) and kind == STRUCT:
            if field in sections:
                raise UnsupportedHeader("Repeated page header section")
            sections[field] = _integers(reader, {1, 2})
        else:
            reader.skip(kind)
    if not {1, 2, 3} <= header.keys():
        raise UnsupportedHeader("Missing page type or sizes")
    data = sections.get(5, {})
    dictionary = sections.get(7, {})
    return PageDetails(header, data.get(1), data.get(2), dictionary.get(1), dictionary.get(2))


def _varint(value):
    if value < 0:
        raise ValueError("Unsigned compact integer cannot be negative")
    out = bytearray()
    while value >= 128:
        out.append(128 | (value & 127))
        value >>= 7
    out.append(value)
    return bytes(out)


def _int(value):
    return _varint(2 * value if value >= 0 else -2 * value - 1)


def _str(value):
    return _varint(len(value)) + value


def _struct(fields):
    out = bytearray()
    previous = 0
    for number, kind, body in fields:
        # This writer emits only the fixed FileMetaData schema below, in field order.
        delta = number - previous
        if not 0 < delta < 16:
            raise ValueError("Unsupported field delta in footer")
        out.append((delta << 4) | kind)
        out.extend(body)
        previous = number
    out.append(0)
    return bytes(out)


def _list(kind, values):
    values = list(values)
    size = len(values)
    header = bytes([(min(size, 15) << 4) | kind])
    if size >= 15:
        header += _varint(size)
    return header + b"".join(values)


def footer(field, dictionary, pages, encodings, created_by, version):
    """One ordinary row group, one required or optional UTF-8 leaf, original Snappy data pages."""
    name = _str(field.name.encode())
    rows = sum(page.rows for page in pages)
    dictionary_size = dictionary.end - dictionary.start if dictionary else 0
    packed_size = dictionary_size + pages[-1].end - pages[0].start
    raw_size = (dictionary.raw_size if dictionary else 0) + sum(page.raw_size for page in pages)
    root = _struct([(4, BINARY, _str(b"schema")), (5, I32, _int(1))])
    leaf = _struct(
        [(1, I32, _int(6)), (3, I32, _int(int(field.nullable))), (4, BINARY, name), (6, I32, _int(0))]
    )  # BYTE_ARRAY with converted type UTF8.
    column = [
        (1, I32, _int(6)),
        (2, LIST, _list(I32, map(_int, encodings))),
        (3, LIST, _list(BINARY, [name])),
        (4, I32, _int(1)),  # SNAPPY
        (5, I64, _int(rows)),
        (6, I64, _int(raw_size)),
        (7, I64, _int(packed_size)),
        (9, I64, _int(4 + dictionary_size)),
    ]
    if dictionary:
        column.append((11, I64, _int(4)))  # The dictionary begins after the file magic.
    chunk = _struct([(2, I64, _int(0)), (3, STRUCT, _struct(column))])
    group = _struct(
        [
            (1, LIST, _list(STRUCT, [chunk])),
            (2, I64, _int(raw_size)),
            (3, I64, _int(rows)),
            (6, I64, _int(packed_size)),
        ]
    )
    fields = [
        (1, I32, _int(version)),
        (2, LIST, _list(STRUCT, [root, leaf])),
        (3, I64, _int(rows)),
        (4, LIST, _list(STRUCT, [group])),
    ]
    if created_by:
        fields.append((6, BINARY, _str(created_by.encode())))
    metadata = _struct(fields)
    return metadata + pack("<I", len(metadata)) + b"PAR1"
