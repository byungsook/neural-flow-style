"""Read the pinned Inception5h protobuf asset without a TensorFlow runtime.

This is a restricted data decoder, not a GraphDef execution engine or a general
model converter. Field numbers follow the public TensorFlow framework .proto
schemas; only the constant encodings used by the hash-pinned asset are accepted.
"""
from __future__ import annotations

import math
import struct


def varint(data: bytes, offset: int) -> tuple[int, int]:
    value = 0
    for shift in range(0, 70, 7):
        if offset >= len(data):
            raise ValueError('Truncated protobuf varint')
        byte = data[offset]
        offset += 1
        if shift == 63 and byte > 1:
            raise ValueError('Protobuf varint exceeds 64 bits')
        value |= (byte & 127) << shift
        if byte < 128:
            return value, offset
    raise ValueError('Invalid protobuf varint')


class Message:
    def __init__(self, data: bytes):
        self.fields = {}
        offset = 0
        while offset < len(data):
            tag, offset = varint(data, offset)
            number, wire = tag >> 3, tag & 7
            if not 0 < number < 2 ** 29:
                raise ValueError('Invalid protobuf field number')
            if wire == 0:
                value, offset = varint(data, offset)
            elif wire in (1, 2, 5):
                if wire == 2:
                    length, offset = varint(data, offset)
                else:
                    length = 8 if wire == 1 else 4
                if length > len(data) - offset:
                    raise ValueError('Truncated protobuf payload')
                value = data[offset:offset + length]
                offset += length
            else:
                raise ValueError(f'Unsupported protobuf wire type: {wire}')
            self.fields.setdefault(number, []).append((wire, value))

    def repeated(self, number: int, wire: int) -> list:
        fields = self.fields.get(number, [])
        if any(actual_wire != wire for actual_wire, _ in fields):
            raise ValueError(f'Unexpected wire type for field {number}')
        return [value for _, value in fields]

    def one(self, number: int, wire: int, default=None):
        values = self.repeated(number, wire)
        if not values and default is not None:
            return default
        if len(values) != 1:
            raise ValueError(f'Expected one value for field {number}')
        return values[0]

    def integers(self, number: int) -> list[int]:
        result = []
        for wire, value in self.fields.get(number, []):
            if wire == 0:
                result.append(value)
            elif wire == 2:
                offset = 0
                while offset < len(value):
                    integer, offset = varint(value, offset)
                    result.append(integer)
            else:
                raise ValueError(f'Unexpected integer encoding for field {number}')
        return result


def graph_nodes(graph_bytes: bytes) -> dict:
    result = {}
    for node_bytes in Message(graph_bytes).repeated(1, 2):
        node = Message(node_bytes)
        name = node.one(1, 2).decode('utf-8')
        if name in result:
            raise ValueError(f'Duplicate graph node: {name}')
        attributes = {}
        for entry_bytes in node.repeated(5, 2):
            entry = Message(entry_bytes)
            key = entry.one(1, 2).decode('utf-8')
            if key in attributes:
                raise ValueError(f'Duplicate node attribute: {key}')
            attributes[key] = Message(entry.one(2, 2))
        result[name] = {'name': name, 'op': node.one(2, 2).decode('utf-8'),
                        'inputs': [value.decode('utf-8') for value in node.repeated(3, 2)],
                        'attributes': attributes}
    return result


def integer_list(attribute: Message) -> list[int]:
    return Message(attribute.one(1, 2)).integers(3)


def float_attribute(attribute: Message) -> float:
    return struct.unpack('<f', attribute.one(4, 5))[0]


def constant_array(attribute: Message):
    import numpy as np

    tensor = Message(attribute.one(8, 2))
    dtype = tensor.one(1, 0)
    if tensor.one(3, 0, 0) != 0:
        raise ValueError('Unsupported TensorProto version')
    shape = Message(tensor.one(2, 2, b''))
    dimensions = tuple(Message(value).one(1, 0, 0) for value in shape.repeated(2, 2))
    if shape.one(3, 0, 0) or any(dimension >= 2 ** 63 for dimension in dimensions):
        raise ValueError('Unknown tensor shape is unsupported')
    if dtype == 1:
        content = tensor.one(4, 2)
        if len(content) != math.prod(dimensions) * 4:
            raise ValueError('Float constant byte count does not match shape')
        array = np.frombuffer(content, dtype='<f4').reshape(dimensions).copy()
        if not np.isfinite(array).all():
            raise ValueError('Nonfinite feature constant')
        return array
    if dtype == 3 and not dimensions and 4 not in tensor.fields:
        values = tensor.integers(7)
        if len(values) != 1:
            raise ValueError('Expected scalar int32 concat axis')
        value = values[0] & 0xffffffff
        return np.array(value if value < 2 ** 31 else value - 2 ** 32, dtype=np.int32)
    raise ValueError('Only raw float32 weights and scalar int32 axes are supported')
