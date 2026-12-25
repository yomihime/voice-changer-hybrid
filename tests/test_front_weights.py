"""Standard PT inputs and cache isolation. No downloads or accelerators."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch, Mock

from hybrid import front_weights, runtime


class FrontWeights(unittest.TestCase):
    def test_legacy_paths_and_partial_upgrade(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(runtime.front_path(root, "vec").name, "content_vec_500.onnx")
            self.assertEqual(runtime.front_path(root, "f0").name, "rmvpe.onnx")
            for name, (filename, _, _) in front_weights.ARCHIVES.items():
                path = root / filename
                path.write_bytes(b"not a checkpoint")
                self.assertEqual(runtime.front_path(root, name), path)
                with self.assertRaisesRegex(ValueError, "Unexpected"):
                    front_weights.read(name, path)

    def test_reuse_corruption_and_source_identity(self):
        try:
            from hybrid import front_graph
        except ModuleNotFoundError as exc:
            if exc.name != "onnx":
                raise
            self.skipTest("Optional ONNX package unavailable")
        with TemporaryDirectory() as tmp:
            path = Path(tmp, "pretrain", "rmvpe.pt")
            path.parent.mkdir()
            path.write_bytes(b"fixture")
            identity = (path.name, "test", hashlib.sha256(path.read_bytes()).hexdigest())
            model = Mock()
            model.SerializeToString.return_value = b"generated"
            with patch.dict(front_graph.ARCHIVES, f0=identity), patch.object(
                    front_graph, "build", return_value=model) as build:
                target = front_graph.convert("f0", path)
                self.assertEqual(target, front_graph.convert("f0", path))
                self.assertEqual(build.call_count, 1)
                target.write_bytes(b"broken")
                self.assertEqual(front_graph.convert("f0", path).read_bytes(), b"generated")
                self.assertEqual(build.call_count, 2)
                path.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "Unexpected"):
                    front_graph.convert("f0", path)
