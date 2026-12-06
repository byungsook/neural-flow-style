import struct
import unittest

import numpy as np

from neural_flow_style.features.graphdef import Message, constant_array, float_attribute, graph_nodes, integer_list, varint


def encode_varint(value):
    result = bytearray()
    while value > 127:
        result.append((value & 127) | 128)
        value >>= 7
    result.append(value)
    return bytes(result)


def field(number, wire, value):
    prefix = encode_varint(number * 8 + wire)
    if wire == 0:
        return prefix + encode_varint(value)
    return prefix + (encode_varint(len(value)) if wire == 2 else b'') + value


class GraphDefDecoderTests(unittest.TestCase):
    def test_varint_and_message_bounds(self):
        self.assertEqual(varint(encode_varint(2 ** 64 - 1), 0), (2 ** 64 - 1, 10))
        for invalid in (b'\x80', b'\x80' * 10, b'\xff' * 9 + b'\x02'):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                varint(invalid, 0)
        for invalid in (b'\x00', b'\x0a\x05ab', b'\x0d\x00', b'\x09\x00', b'\x0b'):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                Message(invalid)

    def test_wrong_wire_missing_and_duplicate_scalar_are_rejected(self):
        for data in (b'', field(1, 0, 2), field(1, 2, b'a') + field(1, 2, b'b')):
            with self.subTest(data=data), self.assertRaises(ValueError):
                Message(data).one(1, 2)

    def test_packed_and_unpacked_integer_list(self):
        packed = field(3, 2, b''.join(encode_varint(value) for value in (1, 2, 2, 1)))
        unpacked = b''.join(field(3, 0, value) for value in (1, 2, 2, 1))
        for data in (packed, unpacked):
            self.assertEqual(integer_list(Message(field(1, 2, data))), [1, 2, 2, 1])

    def test_fixed_float_attribute(self):
        self.assertEqual(float_attribute(Message(field(4, 5, struct.pack('<f', .5)))), .5)

    def test_raw_float_weights_preserve_shape_dtype_and_values(self):
        expected = np.arange(6, dtype=np.float32).reshape(2, 3)
        shape = b''.join(field(2, 2, field(1, 0, size)) for size in expected.shape)
        tensor = field(1, 0, 1) + field(2, 2, shape) + field(4, 2, expected.tobytes())
        actual = constant_array(Message(field(8, 2, tensor)))
        self.assertEqual(actual.dtype, expected.dtype)
        np.testing.assert_array_equal(actual, expected)

    def test_scalar_int_axes_packed_unpacked_and_signed(self):
        for value, expected in ((3, 3), (2 ** 64 - 1, -1)):
            for data in (field(7, 0, value), field(7, 2, encode_varint(value))):
                actual = constant_array(Message(field(8, 2, field(1, 0, 3) + data)))
                self.assertEqual(actual.dtype, np.int32)
                self.assertEqual(actual.shape, ())
                self.assertEqual(int(actual), expected)

    def test_unsupported_and_malformed_tensors_fail_closed(self):
        tensors = (field(1, 0, 2), field(1, 0, 1) + field(4, 2, b'bad'),
                   field(1, 0, 1) + field(4, 2, struct.pack('<f', float('nan'))),
                   field(1, 0, 3) + field(3, 0, 1),
                   field(1, 0, 3) + field(2, 2, field(3, 0, 1)),
                   field(1, 0, 3) + field(2, 2, field(2, 2, field(1, 0, 2 ** 64 - 1))))
        for tensor in tensors:
            with self.subTest(tensor=tensor), self.assertRaises(ValueError):
                constant_array(Message(field(8, 2, tensor)))

    def test_graph_names_inputs_and_attribute_maps(self):
        attribute = field(1, 2, b'T') + field(2, 2, field(6, 0, 1))
        node = field(1, 2, b'feature') + field(2, 2, b'Relu') + field(3, 2, b'input') + field(5, 2, attribute)
        actual = graph_nodes(field(1, 2, node))['feature']
        self.assertEqual(actual['op'], 'Relu')
        self.assertEqual(actual['inputs'], ['input'])
        self.assertEqual(actual['attributes']['T'].one(6, 0), 1)
        with self.assertRaises(ValueError):
            graph_nodes(field(1, 2, node) * 2)
        with self.assertRaises(ValueError):
            graph_nodes(field(1, 2, node + field(5, 2, attribute)))


if __name__ == '__main__':
    unittest.main()
