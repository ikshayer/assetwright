"""CPU-only checks. From the repository root, use the TRELLIS interpreter for JIT tests.

    python -B -m unittest discover -s tests -p test_uv_worker.py
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from assetwright.workers import trellis_cpu_uv as worker


@unittest.skipUnless(importlib.util.find_spec("numba"), "run with the TRELLIS interpreter")
class RasterTests(unittest.TestCase):
    def test_plane_in_both_windings_uses_pixel_centers_and_v_zero_first(self):
        # A triangle clipped to one side of the diagonal, with z = 3 + 2u - v.
        uv = np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float32)
        xyz = np.array([[0, 0, 3], [1, 0, 5], [0, 1, 2]], dtype=np.float32)
        y, x = np.mgrid[:4, :4]
        inside = x + y < 4
        u, v = (x[inside] + 0.5) / 4, (y[inside] + 0.5) / 4
        expected = np.column_stack((u, v, 3 + 2 * u - v))

        for winding in ([0, 1, 2], [2, 1, 0]):
            with self.subTest(winding=winding):
                mask, points, info = worker.rasterize_positions(xyz, np.array([winding]), uv, 4)
                self.assertEqual(mask.dtype, np.bool_)
                np.testing.assert_array_equal(mask, inside)
                np.testing.assert_allclose(points, expected, atol=1e-6)
                self.assertEqual(info["covered_texels"], 10)

    def test_shared_edge_has_one_owner_and_degenerate_faces_are_ignored(self):
        uv = np.array([[0, 0], [1, 0], [0, 1], [1, 1], [0, 1], [1, 0]], dtype=np.float32)
        # Disjoint Z levels make the ownership of every diagonal sample observable.
        xyz = np.column_stack((uv, [1, 1, 1, 2, 2, 2]))
        faces = np.array([[0, 0, 1], [0, 1, 2], [3, 4, 5]], dtype=np.int32)
        mask, points, info = worker.rasterize_positions(xyz, faces, uv, 5)
        self.assertTrue(mask.all())
        self.assertEqual(info["degenerate_uv_triangles"], 1)
        y, x = np.mgrid[:5, :5]
        np.testing.assert_allclose(points[:, 2].reshape(5, 5), np.where(x + y <= 4, 1, 2))

    def test_invalid_input_fails_before_any_out_of_bounds_read(self):
        xyz = np.eye(3, dtype=np.float32)
        uv = xyz[:, :2]
        for faces, coords, size in (
            ([[0, 1, -1]], uv, 4),
            ([[0, 1, 3]], uv, 4),
            ([[0, 1, 2]], uv * 2, 4),
            ([[0, 1, 2]], np.full_like(uv, np.nan), 4),
            ([[0, 1, 2]], uv, 0),
            ([[0, 1, 2]], uv, 4097),
            ([[0, 0, 1]], uv, 4),
        ):
            with self.subTest(faces=faces, uv=coords, size=size), self.assertRaises(ValueError):
                worker.rasterize_positions(xyz, np.asarray(faces), coords, size)


class GuardTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        folder = Path(temporary.name)
        self.main = folder / "main.py"
        self.main.write_bytes(b"")
        self.report = folder / "uv-bake.json"
        paths, pins = {}, {}
        for name in worker.PINS:
            source = f"# Test fixture {name}\n".encode()
            paths[name] = folder / f"{name}.py"
            paths[name].write_bytes(source.replace(b"\n", b"\r\n"))
            pins[name] = hashlib.sha256(source).hexdigest()
        self.enterContext(patch.object(worker, "source_paths", return_value=paths))
        self.enterContext(patch.dict(worker.PINS, pins))
        self.source = paths["gguf_nodes"]

    def test_changed_source_aborts_before_worker_start(self):
        self.source.write_bytes(b"# altered\n")
        with self.assertRaises(RuntimeError):
            worker.RendererGuard(self.main, self.report)
        self.assertFalse(self.report.exists())

    def test_guard_blocks_renderer_imports_and_restores_import_state(self):
        blocked = ("nvdiffrast", "_nvdiffrast_c", "nvdiffrec_render", "nvdiffrec")

        class DetectLeak:
            def find_spec(self, fullname, path=None, target=None):
                if fullname in blocked:
                    raise AssertionError(f"renderer name reached normal import resolution: {fullname}")

        # A missing renderer package must not cause a false pass.
        before = sys.meta_path.copy()
        with patch.object(sys, "meta_path", [DetectLeak(), *before]):
            original = sys.meta_path.copy()
            with worker.RendererGuard(self.main, self.report):
                for name in blocked:
                    with self.subTest(name=name), self.assertRaises(ModuleNotFoundError):
                        importlib.import_module(name)
            self.assertEqual(sys.meta_path, original)
        self.assertFalse(self.report.exists())


class ReportTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "uv-bake.json"
        self.receipt = {"size": 2048, "verified_sources": {"gguf_nodes": "a" * 64}}
        if os.name == "nt":
            self.enterContext(patch("os.link", side_effect=OSError("hard links unavailable")))

    def test_complete_json_is_staged_before_publication(self):
        publish = "rename" if os.name == "nt" else "link"
        operation = getattr(os, publish)

        def observe(source, destination, *args, **kwargs):
            self.assertEqual(Path(destination), self.path)
            self.assertFalse(self.path.exists())
            self.assertEqual(Path(source).parent, self.path.parent)
            self.assertEqual(json.loads(Path(source).read_bytes()), self.receipt)
            return operation(source, destination, *args, **kwargs)

        with patch.object(os, publish, side_effect=observe) as observed:
            worker._publish_report(self.path, self.receipt)
        observed.assert_called_once()
        self.assertEqual(json.loads(self.path.read_bytes()), self.receipt)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_collision_preserves_first_receipt_and_discards_pending_file(self):
        original = b'{"size": 512}\n'
        self.path.write_bytes(original)
        with self.assertRaises(FileExistsError):
            worker._publish_report(self.path, self.receipt)
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])
