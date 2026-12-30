"""Launch AssetWright's private TRELLIS server with CPU UV baking.

Only two hash-verified GGUF export methods use the new rasterizer. Original
CuMesh unwrapping, BVH projection, sparse sampling and PBR packing stay in place.
The installed source and bytecode caches are never rewritten by this worker.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.abc
import importlib.machinery
import json
import os
import runpy
import sys
import sysconfig
import time
from functools import cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

SCHEMA = "assetwright.trellis-cpu-uv.v1"
IMPLEMENTATION = "numba-cpu-uv-v1"
DENIED = ("nvdiffrast", "_nvdiffrast_c", "nvdiffrec_render", "nvdiffrec")
# Pinned node and wheel sources, with CRLF normalized for Git on Windows.
PINS = {
    "gguf_nodes": "d58f0d9beaaaa21ea4e0c67a234b3c412ac79e3f7b994018f1e82539f878a166",
    "gguf_package": "1cf6e21d1e7d4af6ef33cced8a9faae636098a1ed359d3b2e12908db12157eda",
    "gguf_image_pipeline": "9be0e4ec4634cf394ea2b13eb5d373eb8372d236fd84c123072f2ffd0fd0df70",
    "gguf_texture_pipeline": "15f5051b5d3643a1f5be31d1b4c49adf303730ae1fb3afc9a175e2bcd68eac95",
    "ovoxel_package": "ca30e1545d11f3e862b7d11b31af6200427c91482f11d8b543982d692cd8588b",
    "ovoxel_postprocess": "86b95e7abf995ab7a76afa3c4b2eea0ace2b3bb0693173b603905dafb993acfb",
}
OPTIONAL_PINS = {
    "original_nodes": "e84a4cbcb19f94682af77e5ea460bd4b0a7bdd348c8e405d8d41ea130c400b95",
    "original_package": "8be787f50bac972c861b08f749018de4589e2c965e9e35c5b963b184387c0c5c",
    "original_image_pipeline": "2ab57a9a9fdb40018f2be5d1e6264fa44c9aac95e94b884214aa51cd311ca53b",
    "original_texture_pipeline": "100d9b91aea42e235dd19c20a59abdfd526378ca1dea13a8c7b528c8db4cdfe3",
}


@cache
def _kernels():
    # The launcher can be imported by the CLI without importing worker dependencies.
    import numpy as np
    from numba import njit

    @njit(cache=False)
    def _owners(uvs, faces, size):
        owner = np.full((size, size), -1, dtype=np.int32)
        degenerate = 0
        for face_id in range(len(faces)):
            a, b, c = faces[face_id]
            ax, ay = uvs[a, 0] * size, uvs[a, 1] * size
            bx, by = uvs[b, 0] * size, uvs[b, 1] * size
            cx, cy = uvs[c, 0] * size, uvs[c, 1] * size
            den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
            if abs(den) < 1e-14:
                degenerate += 1
                continue
            left = max(0, int(np.ceil(min(ax, bx, cx) - 0.5)))
            right = min(size - 1, int(np.floor(max(ax, bx, cx) - 0.5)))
            bottom = max(0, int(np.ceil(min(ay, by, cy) - 0.5)))
            top = min(size - 1, int(np.floor(max(ay, by, cy) - 0.5)))
            for y in range(bottom, top + 1):
                py = y + 0.5
                for x in range(left, right + 1):
                    px = x + 0.5
                    wa = ((by - cy) * (px - cx) + (cx - bx) * (py - cy)) / den
                    wb = ((cy - ay) * (px - cx) + (ax - cx) * (py - cy)) / den
                    wc = 1.0 - wa - wb
                    # Inclusive shared edges use first-face ownership, deterministically.
                    if wa >= -1e-10 and wb >= -1e-10 and wc >= -1e-10 and owner[y, x] < 0:
                        owner[y, x] = face_id
        return owner, degenerate

    @njit(cache=False)
    def _positions(vertices, faces, uvs, owners, count):
        size = owners.shape[0]
        output = np.empty((count, 3), dtype=np.float32)
        at = 0
        for y in range(size):
            for x in range(size):
                face_id = owners[y, x]
                if face_id < 0:
                    continue
                a, b, c = faces[face_id]
                ax, ay = uvs[a, 0] * size, uvs[a, 1] * size
                bx, by = uvs[b, 0] * size, uvs[b, 1] * size
                cx, cy = uvs[c, 0] * size, uvs[c, 1] * size
                den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
                wa = ((by - cy) * (x + 0.5 - cx) + (cx - bx) * (y + 0.5 - cy)) / den
                wb = ((cy - ay) * (x + 0.5 - cx) + (ax - cx) * (y + 0.5 - cy)) / den
                wc = 1.0 - wa - wb
                for axis in range(3):
                    output[at, axis] = (
                        wa * vertices[a, axis] + wb * vertices[b, axis] + wc * vertices[c, axis]
                    )
                at += 1
        return output

    return _owners, _positions


def rasterize_positions(
    vertices: np.ndarray, faces: np.ndarray, uvs: np.ndarray, size: int
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Return boolean [H,W] mask, packed valid XYZ in C mask order, and metrics."""
    import numpy as np

    _owners, _positions = _kernels()
    if type(size) is not int or not 1 <= size <= 4096:
        raise ValueError("UV raster size must be an integer in [1,4096]")
    vertices = np.ascontiguousarray(vertices, dtype=np.float32)
    faces_input = np.asarray(faces)
    uvs = np.ascontiguousarray(uvs, dtype=np.float64)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) == 0:
        raise ValueError("vertices must be nonempty [N,3]")
    if faces_input.ndim != 2 or faces_input.shape[1] != 3 or len(faces_input) == 0:
        raise ValueError("faces must be nonempty [F,3]")
    if not np.issubdtype(faces_input.dtype, np.integer):
        raise TypeError("face indices must be integers")
    if (
        len(faces_input) >= np.iinfo(np.int32).max
        or faces_input.min() < 0
        or faces_input.max() >= len(vertices)
        or faces_input.max() > np.iinfo(np.int32).max
    ):
        raise ValueError("triangle indices exceed the supported vertex range")
    if (
        uvs.shape != (len(vertices), 2)
        or not np.isfinite(vertices).all()
        or not np.isfinite(uvs).all()
    ):
        raise ValueError("UV/position shapes or finite values are invalid")
    if uvs.min() < -1e-6 or uvs.max() > 1.0 + 1e-6:
        raise ValueError("UV atlas coordinates must fit [0,1]")
    uvs = np.clip(uvs, 0, 1)
    faces = np.ascontiguousarray(faces_input, dtype=np.int32)
    owners, degenerate = _owners(uvs, faces, size)
    mask = owners >= 0
    count = int(mask.sum())
    if count == 0:
        raise ValueError("UV raster contains no covered texels")
    positions = _positions(vertices, faces, uvs, owners, count)
    if not np.isfinite(positions).all():
        raise ValueError("interpolated UV positions are nonfinite")
    return (
        mask,
        positions,
        {
            "implementation": IMPLEMENTATION,
            "size": size,
            "triangles": len(faces),
            "degenerate_uv_triangles": int(degenerate),
            "covered_texels": count,
            "coverage_fraction": count / (size * size),
            "row_origin": "v=0 at row 0",
            "edge_policy": "inclusive pixel centers; deterministic first-face ownership",
            "numba_disk_cache": False,
        },
    )


def source_paths(main: Path) -> dict[str, Path]:
    nodes = main.parent / "custom_nodes"
    voxel = Path(sysconfig.get_path("purelib")) / "o_voxel"
    result = {
        "ovoxel_package": voxel / "__init__.py",
        "ovoxel_postprocess": voxel / "postprocess.py",
    }
    for name, directory, package in (
        ("gguf", "ComfyUI-Trellis2-GGUF", "trellis2_gguf"),
        ("original", "ComfyUI-Trellis2", "trellis2"),
    ):
        base = nodes / directory
        if name == "original" and not base.exists():
            continue
        pipelines = base / package / "pipelines"
        result[name + "_package"] = base / "__init__.py"
        result[name + "_nodes"] = base / "nodes.py"
        result[name + "_image_pipeline"] = pipelines / "trellis2_image_to_3d.py"
        result[name + "_texture_pipeline"] = pipelines / "trellis2_texturing.py"
    return result


def check_source(name: str, data: bytes) -> str:
    data = data.replace(b"\r\n", b"\n")
    expected = PINS.get(name) or OPTIONAL_PINS.get(name)
    if hashlib.sha256(data).hexdigest() != expected:
        raise RuntimeError(
            f"TRELLIS source hash mismatch for {name}. Restore the pinned version in docs/SETUP.md."
        )
    return data.decode("utf-8-sig")


def _adapt(source: str, kind: str) -> ast.Module:
    # The pin fixes the exact boundaries. Keep line numbers for worker tracebacks.
    lines = source.splitlines(keepends=True)
    if kind == "gguf_nodes":
        for start, end in ((1260, 1280), (1988, 2009)):
            if (
                lines[start - 1].strip() != "ctx = dr.RasterizeCudaContext()"
                or lines[end - 1].strip() != "valid_pos = pos[mask]"
            ):
                raise RuntimeError("unexpected UV baking statements in GGUF nodes")
            lines[start - 1 : end] = [
                "        mask, valid_pos = _assetwright_bake(out_vertices, out_faces, out_uvs, texture_size)\n"
            ] + ["\n"] * (end - start)
    tree = ast.parse("".join(lines))
    imports = [
        n
        for n in tree.body
        if isinstance(n, ast.Import)
        and len(n.names) == 1
        and n.names[0].name == "nvdiffrast.torch"
        and n.names[0].asname == "dr"
    ]
    if len(imports) != 1:
        raise RuntimeError(f"unexpected renderer import in {kind}")
    tree.body.remove(imports[0])
    # Any unsupported renderer methods still require the real package and
    # explicitly fail at the import guard if someone invokes them.
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and any(
            isinstance(child, ast.Name) and child.id == "dr" and isinstance(child.ctx, ast.Load)
            for child in ast.walk(node)
        ):
            node.body.insert(int(ast.get_docstring(node) is not None), imports[0])
    return tree


class _NodeLoader(importlib.machinery.SourceFileLoader):
    """Compile only verified source, regardless of existing .pyc files."""

    def __init__(self, fullname, path, kind, bake):
        super().__init__(fullname, path)
        self.kind = kind
        self.bake = bake

    def get_code(self, fullname):
        source = check_source(self.kind, self.get_data(self.path))
        return compile(_adapt(source, self.kind), self.path, "exec", dont_inherit=True)

    def exec_module(self, module):
        if self.kind == "gguf_nodes":
            module._assetwright_bake = self.bake
        super().exec_module(module)


def _loaded_renderers() -> list[str]:
    return [name for name in tuple(sys.modules) if name.partition(".")[0] in DENIED]


class RendererGuard(importlib.abc.MetaPathFinder):
    """Run one verified bake, blocking the unused rendering packages until worker exit."""

    def __init__(self, main: Path, report: Path):
        if (
            not report.is_absolute()
            or report.suffix.lower() != ".json"
            or not report.parent.is_dir()
        ):
            raise ValueError(
                "UV report requires an absolute JSON path in an existing job directory"
            )
        if report.exists() or report.is_symlink():
            raise ValueError(f"UV report already exists: {report}")
        self.report = report
        self.worker_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        sources = source_paths(main)
        self.verified_sources = dict(PINS)
        if "original_package" in sources:
            self.verified_sources.update(OPTIONAL_PINS)
        if sources.keys() != self.verified_sources.keys():
            raise RuntimeError("incomplete TRELLIS source set")
        self.targets = {}
        for name, path in sources.items():
            check_source(name, path.read_bytes())
            if not name.endswith("_package"):
                self.targets[path.resolve()] = name
        self.stems = {path.stem for path in self.targets}

    def __enter__(self):
        if _loaded_renderers():
            raise RuntimeError("forbidden renderer already loaded before worker startup")
        sys.meta_path.insert(0, self)
        return self

    def __exit__(self, *_exc):
        sys.meta_path.remove(self)

    def find_spec(self, fullname, path=None, target=None):
        if fullname.partition(".")[0] in DENIED:
            raise ModuleNotFoundError(
                f"Renderer disabled in AssetWright: {fullname}", name=fullname
            )
        if fullname.rpartition(".")[2] not in self.stems:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or not spec.origin:
            return None
        kind = self.targets.get(Path(spec.origin).resolve())
        if not kind:
            return None
        spec.loader = _NodeLoader(fullname, spec.origin, kind, self.bake)
        return spec

    def bake(self, vertices, faces, uvs, texture_size):
        import torch

        started = time.perf_counter()
        mask, positions, metrics = rasterize_positions(
            vertices.detach().to(device="cpu", dtype=torch.float32).numpy(),
            faces.detach().cpu().numpy(),
            uvs.detach().to(device="cpu", dtype=torch.float32).numpy(),
            int(texture_size),
        )
        mask_gpu = torch.from_numpy(mask).to(device=vertices.device)
        valid_gpu = torch.from_numpy(positions).to(device=vertices.device, dtype=vertices.dtype)
        if _loaded_renderers():
            raise RuntimeError("forbidden renderer detected during CPU UV baking")
        receipt = {
            **metrics,
            "schema": SCHEMA,
            "blocked_packages": list(DENIED),
            "loaded_forbidden_packages": [],
            "worker_sha256": self.worker_sha256,
            "verified_sources": self.verified_sources,
            "elapsed_seconds": time.perf_counter() - started,
        }
        _publish_report(self.report, receipt)
        return mask_gpu, valid_gpu


def _publish_report(path: Path, receipt: dict) -> None:
    """Atomically publish once, before the server owner terminates the worker."""
    temp = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temp = Path(stream.name)
            stream.write(json.dumps(receipt, allow_nan=False, indent=2).encode("utf-8"))
        # Windows rename refuses to overwrite. POSIX rename may silently replace.
        if os.name == "nt":
            os.rename(temp, path)
        else:
            os.link(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--worker", type=Path, required=True)
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not args.worker.is_absolute() or args.worker.name != "main.py" or not args.worker.is_file():
        parser.error("worker must point to ComfyUI's absolute main.py")
    if args.arguments[:1] != ["--"]:
        parser.error("expected -- before ComfyUI arguments")
    with RendererGuard(args.worker, args.report):
        sys.argv = [str(args.worker), *args.arguments[1:]]
        sys.path[0] = str(args.worker.parent)
        runpy.run_path(str(args.worker), run_name="__main__")


if __name__ == "__main__":
    main()
