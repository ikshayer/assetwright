"""Turn one picture into a rigged mesh with AniGen, on a 12 GB GPU.

Runs in the AniGen environment, not in assetwright's:
    python generate_rigged_anigen.py <AniGen source> <weights folder> <hub> <cutout.png> <output folder>

Upstream asks for 18 GB because it keeps every model on the GPU. Here each one is read from disk for
its own stage and then dropped, so neither the GPU nor RAM holds them all. `anigen_shims` stands in for spconv, FlashAttention and PyTorch3D.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

os.environ["ATTN_BACKEND"] = "flash_attn"  # the shim, which calls PyTorch's own attention

import numpy as np
import psutil
import torch
import trimesh
from easydict import EasyDict
from PIL import Image

SHAPE, SURFACE = "ckpts/anigen/ss_flow_solo", "ckpts/anigen/slat_flow_auto"
STAGES = {  # pipeline method: the models it uses. Each is used once per run.
    "preprocess_image": ("dsine",),
    "get_cond": ("image_cond_model",),
    "sample_sparse_structure": ("ss_flow_model", "ss_decoder"),
    "sample_slat": ("slat_flow_model",),
    "decode_slat": ("slat_decoder",),
}


def load(name: str, pipeline) -> object:
    from anigen.utils.image_utils import load_dsine
    from anigen.utils.model_utils import load_decoder, load_model_from_path

    shape, surface = pipeline.ss_config.dataset.args, pipeline.slat_config.dataset.args
    return {
        "dsine": load_dsine,
        "image_cond_model": lambda: torch.hub.load(
            "./ckpts/dinov2", "dinov2_vitl14_reg", pretrained=True, source="local").cuda().eval(),
        "ss_flow_model": lambda: load_model_from_path(SHAPE, "denoiser", "cuda")[0],
        "ss_decoder": lambda: load_decoder(shape.ss_dec_path, shape.ss_dec_ckpt, "cuda"),
        "slat_flow_model": lambda: load_model_from_path(SURFACE, "denoiser", "cuda")[0],
        "slat_decoder": lambda: load_decoder(surface.slat_dec_path, surface.slat_dec_ckpt, "cuda"),
    }[name]()


def load_only_when_needed(pipeline, report: dict) -> None:
    def wrap(name: str, needs: tuple[str, ...]) -> None:
        stage = getattr(pipeline, name)

        def run(*args, **kwargs):
            torch.cuda.reset_peak_memory_stats()
            started = time.monotonic()
            for model in needs:
                pipeline.models[model] = load(model, pipeline)
            loaded = time.monotonic()
            try:
                return stage(*args, **kwargs)
            finally:
                for model in needs:
                    del pipeline.models[model]
                gc.collect()
                torch.cuda.empty_cache()
                report[name] = {"load_seconds": round(loaded - started, 1),
                                "seconds": round(time.monotonic() - loaded, 1),
                                "peak_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2),
                                "ram_gb": round(psutil.Process().memory_info().peak_wset / 2**30, 2)}
                print(name, report[name], flush=True)

        setattr(pipeline, name, run)

    for name, needs in STAGES.items():
        wrap(name, needs)


def parents_first(parents: np.ndarray) -> list[int]:
    """AniGen lists its joints in any order; `creature` needs each one after its parent."""
    def depth(joint: int) -> int:
        return 0 if parents[joint] < 0 else 1 + depth(parents[joint])
    return sorted(range(len(parents)), key=depth)


def save_parts(result: dict, output: Path) -> None:
    """The mesh without its skeleton, and the skeleton as the rig.npz that `creature` reads."""
    mesh = result["mesh"]
    to_gltf = np.array([[-1, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=float)  # upstream's own turn
    texture = Image.fromarray(np.asarray(result["texture_image"]))
    matte = trimesh.visual.material.PBRMaterial(baseColorTexture=texture, metallicFactor=0.0,
                                                roughnessFactor=1.0)
    look = trimesh.visual.TextureVisuals(uv=mesh.visual.uv, material=matte)
    bare = trimesh.Trimesh(np.asarray(mesh.vertices) @ to_gltf, mesh.faces, visual=look, process=False)
    bare.export(output / "mesh.glb")
    parents = np.asarray(result["parents"], np.int64).reshape(-1)
    order = parents_first(parents)
    place = np.argsort(order)
    np.savez_compressed(output / "rig.npz",
                        vertices=(np.asarray(mesh.vertices) @ to_gltf).astype(np.float32),
                        heads=(np.asarray(result["joints"])[order] @ to_gltf).astype(np.float32),
                        weights=np.asarray(result["skin_weights"], np.float32)[:, order],
                        parents=np.array([-1 if p < 0 else place[p] for p in parents[order]]))


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("source", "weights", "hub", "image", "output"):
        parser.add_argument(name, type=lambda text: Path(text).resolve())
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    sys.path[:0] = [str(Path(__file__).with_name("anigen_shims")), str(args.source)]
    os.chdir(args.weights)  # upstream looks for ./ckpts
    torch.hub.set_dir(str(args.hub))

    import geffnet
    create = geffnet.create_model
    # Its weights are part of dsine.pt, so do not download them again.
    geffnet.create_model = lambda name, pretrained=False, **kw: create(name, pretrained=False, **kw)
    from anigen.pipelines.anigen_image_to_3d import AnigenImageTo3DPipeline

    picture = Image.open(args.image)
    if picture.mode != "RGBA":
        raise SystemExit("give it a cutout with a transparent background")
    report: dict = {}
    started = time.monotonic()
    with torch.no_grad():
        read = torch.load  # mapped from disk, so a model is never in RAM twice
        torch.load = lambda *a, **kw: read(*a, **{"mmap": True, "weights_only": True} | kw)
        pipeline = AnigenImageTo3DPipeline({}, *(
            EasyDict(json.loads(Path(path, "config.json").read_text())) for path in (SHAPE, SURFACE)))
        type(pipeline).device = property(lambda self: torch.device("cuda"))
        load_only_when_needed(pipeline, report)
        torch.cuda.reset_peak_memory_stats()
        result = pipeline.run(picture, seed=args.seed, output_glb=str(args.output / "rigged.glb"))
    save_parts(result, args.output)
    result["processed_image"].save(args.output / "processed_image.png")
    result["processed_normal"].save(args.output / "processed_normal.png")
    report["finishing"] = {"peak_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2)}
    report |= {"joints": len(result["joints"]), "faces": len(result["mesh"].faces),
               "total_seconds": round(time.monotonic() - started, 1)}
    (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
