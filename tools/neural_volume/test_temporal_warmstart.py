import json
import struct
import tempfile
import unittest
from pathlib import Path

from temporal_warmstart import WarmStartError, load_warm_start, validate_compatibility


def make_checkpoint(*, flags=3, duplicate_domain=False, trailing=b""):
    config = {
        "backend": "tiny-cuda-nn",
        "upstream_commit": "abc123",
        "param_precision": "float32",
        "encoding": {"otype": "HashGrid"},
        "network": {"otype": "CutlassMLP"},
    }
    encoded = json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    identity = (1.0, 0.0, 0.0, 0.0,
                0.0, 1.0, 0.0, 0.0,
                0.0, 0.0, 1.0, 0.0,
                0.0, 0.0, 0.0, 1.0)
    chunks = [
        b"ZNVM0001", struct.pack("<II", 1, flags), bytes.fromhex("11" * 32),
        struct.pack("<I", 4), b"test",
        struct.pack("<Iffff", 2, 0.0, 1.0, 1.0, 1.0),
        struct.pack("<16d", *identity),
        struct.pack("<IIIff", 128, 2000, 32768, 0.01, 0.001),
        struct.pack("<I", len(encoded)), encoded,
        struct.pack("<QQQQ", 0, 2 if duplicate_domain else 1, 1, 2),
    ]
    for _ in range(2 if duplicate_domain else 1):
        chunks.extend([
            struct.pack("<iii", 0, 0, 0), struct.pack("<iii", 0, 0, 0),
            struct.pack("<Qf", 1, 0.5), struct.pack("<I", 0),
            struct.pack("<fffffII", 1.0, 1.0, 1.0, 1.0, -1.0, 1, 1),
            struct.pack("<I", 1), struct.pack("<iii", 0, 0, 0),
            struct.pack("<IH", 1, 7), struct.pack("<I", 1),
            struct.pack("<Hf", 3, 0.75),
        ])
    chunks.append(trailing)
    return b"".join(chunks), config, identity


class TemporalWarmStartTests(unittest.TestCase):
    def test_reads_checkpoint_weights_and_domain_index(self):
        data, config, identity = make_checkpoint()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "frame_0001.znvm"
            path.write_bytes(data)
            model = load_warm_start(path)
        self.assertEqual(model["domain_size"], 128)
        self.assertEqual(model["architecture"]["backend"], "tiny-cuda-nn")
        self.assertEqual(model["domains"][(0, 0, 0)]["classifier_params"], (0.5,))
        self.assertEqual(model["domains"][(0, 0, 0)]["regressor"], None)
        metadata = {
            "grid_class": 2,
            "voxel_size": [1.0, 1.0, 1.0],
            "index_to_world_affine_row_major": list(identity),
        }
        validate_compatibility(model, metadata, 128, config)

    def test_rejects_duplicate_domain_keys(self):
        data, _, _ = make_checkpoint(duplicate_domain=True)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "duplicate.znvm"
            path.write_bytes(data)
            with self.assertRaises(WarmStartError):
                load_warm_start(path)

    def test_allows_animated_affine_transform(self):
        data, config, identity = make_checkpoint()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "frame.znvm"
            path.write_bytes(data)
            model = load_warm_start(path)
        metadata = {
            "grid_class": 2,
            "voxel_size": [1.0, 1.0, 1.0],
            "index_to_world_affine_row_major": [2.0 if i == 0 else v for i, v in enumerate(identity)],
        }
        # The neural field is evaluated in index space; the current frame keeps
        # its own affine transform in the new checkpoint.
        validate_compatibility(model, metadata, 128, config)

    def test_rejects_changed_domain_size(self):
        data, config, identity = make_checkpoint()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "frame.znvm"
            path.write_bytes(data)
            model = load_warm_start(path)
        metadata = {
            "grid_class": 2,
            "voxel_size": [1.0, 1.0, 1.0],
            "index_to_world_affine_row_major": list(identity),
        }
        with self.assertRaisesRegex(WarmStartError, "domain size changed"):
            validate_compatibility(model, metadata, 64, config)

    def test_rejects_trailing_bytes(self):
        data, _, _ = make_checkpoint(trailing=b"x")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trailing.znvm"
            path.write_bytes(data)
            with self.assertRaisesRegex(WarmStartError, "trailing bytes"):
                load_warm_start(path)


if __name__ == "__main__":
    unittest.main()
