import json
import struct
import tempfile
import unittest
from pathlib import Path

from dihong.core.composition import CompositionError, reconstruct_rows
from dihong.core.weight_import import SafeTensorFile, WeightImportError, decode_values, import_safetensors_tensor


def bf16(value):
    bits = struct.unpack("<I", struct.pack("<f", value))[0] >> 16
    return struct.pack("<H", bits)


class SafeTensorImportTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.path = self.root / "sample.safetensors"
        self._write(self.path)

    def tearDown(self):
        self.temporary.cleanup()

    @staticmethod
    def _write(path, *, overlap=False):
        payloads = {
            "norm": (b"".join(bf16(value) for value in (1.0, -2.0, 0.5)), [3], "BF16"),
            "matrix": (struct.pack("<8f", *range(8)), [4, 2], "F32"),
            "fp8": (bytes((0x38, 0x30)), [2], "F8_E4M3"),
        }
        header = {"__metadata__": {"format": "pt"}}
        body = bytearray()
        for name, (raw, shape, dtype) in payloads.items():
            start = len(body)
            body.extend(raw)
            header[name] = {"shape": shape, "dtype": dtype, "data_offsets": [start, len(body)]}
        if overlap:
            header["fp8"]["data_offsets"][0] -= 1
        encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
        path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + body)

    def test_header_and_complete_natural_vector(self):
        source = SafeTensorFile(self.path)
        self.assertEqual([item.name for item in source.tensors()], ["fp8", "matrix", "norm"])
        imported = import_safetensors_tensor(self.path, "norm")
        self.assertEqual(imported.shape, (3,))
        self.assertEqual(imported.values, (1.0, -2.0, 0.5))
        self.assertIn("complete-tensor", imported.natural_boundary)
        self.assertIn("header_sha256=", imported.source_ref)
        self.assertIn("payload_sha256=", imported.source_ref)

    def test_complete_rows_round_trip_without_numpy(self):
        source = SafeTensorFile(self.path)
        plan = source.plan_rows("matrix", max_parameters=4)
        self.assertEqual([(part.start, part.stop) for part in plan], [(0, 2), (2, 4)])
        parts = tuple(source.import_rows("matrix", part.start, part.stop) for part in plan)
        shape, values = reconstruct_rows(parts)
        self.assertEqual(shape, (4, 2))
        self.assertEqual(values, tuple(float(value) for value in range(8)))
        self.assertTrue(all(part.parameter_count <= 4 for part in parts))

    def test_fp8_decode_and_bounded_failures(self):
        self.assertEqual(decode_values(bytes((0x38, 0x30)), "F8_E4M3"), (1.0, 0.5))
        source = SafeTensorFile(self.path)
        with self.assertRaises(WeightImportError):
            source.import_rows("matrix", 0, 5)
        with self.assertRaises(WeightImportError):
            source.import_rows("norm", 0, 1)
        with self.assertRaises(WeightImportError):
            source.import_tensor("matrix", max_values=4)
        with self.assertRaises(CompositionError):
            source.import_tensor("matrix", cap_target=4)

    def test_overlap_and_selected_data_mutation_are_detected(self):
        before = SafeTensorFile(self.path).import_tensor("norm")
        raw = bytearray(self.path.read_bytes())
        info = SafeTensorFile(self.path).tensor("norm")
        raw[info.absolute_start] ^= 0x01
        self.path.write_bytes(raw)
        after = SafeTensorFile(self.path).import_tensor("norm")
        self.assertNotEqual(before.source_ref, after.source_ref)
        overlap_path = self.root / "overlap.safetensors"
        self._write(overlap_path, overlap=True)
        with self.assertRaises(WeightImportError):
            SafeTensorFile(overlap_path)


if __name__ == "__main__":
    unittest.main()
