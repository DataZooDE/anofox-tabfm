# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.5.5", "onnx==1.22.0"]
# ///
"""Exporter shape regression: contiguous conversion must retain rank zero."""
import struct
import tempfile
from pathlib import Path
import unittest
import numpy as np
import onnx
import pack


class PackingTests(unittest.TestCase):
    def test_inline_scalar_retains_logical_shape(self):
        scalar = onnx.numpy_helper.from_array(np.array(1.0, dtype=np.float32), 'scalar')
        graph = onnx.helper.make_model(onnx.helper.make_graph([], 'scalar', [], [], [scalar]))
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'empty.safetensors'
            source.write_bytes(struct.pack('<Q', 2) + b'{}')
            arrays = pack.load_arrays(graph, {'initializers': {}}, source)
        self.assertEqual(arrays['scalar'].shape, ())
        self.assertEqual(arrays['scalar'].tobytes(), scalar.raw_data)


if __name__ == '__main__':
    unittest.main()
