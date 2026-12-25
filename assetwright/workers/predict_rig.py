"""Predict a humanoid skeleton and skin weights with Make-It-Animatable (MIT / Apache-2.0).

Runs in the rig environment. Writes joints and weights in the mesh file's own coordinates and
leaves the mesh alone; `workers/bind.py` does the skinning in Blender.

usage: predict_rig.py <mia source> <mia weights> <mesh.glb> <out.npz> [--no-fingers]
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import types
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import trimesh
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from assetwright import skeleton

SAMPLES = 32768
HAND_SHARE = 0.5  # the checkpoints were trained with half the samples around the hands
VERTEX_CHUNK = 50_000
SEED = 0
SMOOTHING_PASSES = 8


def import_mia(source: Path):
    """Import the model code without Blender or its bundled Mixamo character.

    `util/dataset_mixamo.py` reads a bone hierarchy from an Adobe FBX at import time. Only the
    parent/child relations are used, so give it those from our own skeleton instead.
    """
    sys.path.insert(0, str(source))
    mia_of = dict(zip(skeleton.NAMES, skeleton.MIA_NAMES))
    bones = {mia: SimpleNamespace(name=mia, children=[]) for mia in skeleton.MIA_NAMES}
    for name, parent in skeleton.BONES:
        if parent is not None:
            bones[mia_of[parent]].children.append(bones[mia_of[name]])

    import util
    blender_stub = types.ModuleType("util.blender_utils")
    blender_stub.bpy = None
    blender_stub.Object = object
    sys.modules["util.blender_utils"] = util.blender_utils = blender_stub

    path = source / "util" / "dataset_mixamo.py"
    code = path.read_text(encoding="utf-8")
    original = "KINEMATIC_TREE = get_kinematic_tree(TEMPLATE_PATH, BONES_IDX_DICT)"
    if code.count(original) != 1:
        raise SystemExit("Make-It-Animatable source changed: hierarchy line not found")
    code = code.replace(original, "KINEMATIC_TREE = build_skeleton(_ARMATURE, BONES_IDX_DICT)")
    spec = importlib.util.spec_from_file_location("util.dataset_mixamo", path)
    module = importlib.util.module_from_spec(spec)
    module._ARMATURE = SimpleNamespace(data=SimpleNamespace(bones=bones))
    sys.modules["util.dataset_mixamo"] = util.dataset_mixamo = module
    exec(compile(code, str(path), "exec"), module.__dict__)  # noqa: S102 - pinned local source
    if tuple(module.BONES_IDX_DICT) != skeleton.MIA_NAMES:
        raise SystemExit("Make-It-Animatable joint order differs from skeleton.MIA_NAMES")

    from model import PCAE
    from util.utils import get_normalize_transform, sample_mesh
    return PCAE, module, get_normalize_transform, sample_mesh


def clean_weights(weights: torch.Tensor, above_head: torch.Tensor, fingers: bool) -> torch.Tensor:
    """Drop influences from unrelated body parts."""
    names = skeleton.NAMES
    if not fingers:
        for i, name in enumerate(names):
            if skeleton.is_finger(name):
                weights[:, skeleton.INDEX[f"hand.{name[-1]}"]] += weights[:, i]
                weights[:, i] = 0
    weights[above_head] = 0
    weights[above_head, skeleton.INDEX["head"]] = 1
    regions = [skeleton.exclusive_region(name) for name in names]
    conflict = torch.tensor([[skeleton.regions_conflict(a, b) for b in regions] for a in regions])
    weights[conflict[weights.argmax(dim=-1)]] = 0
    return weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-10)


def smooth_weights(weights: np.ndarray, vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Blend weights along the surface, then keep the four strongest per vertex.

    The model scores each point alone, so a few points on one armour plate can follow a different
    bone from the rest and get pulled out into spikes.
    """
    # UV seams split vertices; weld them so smoothing crosses seams and both sides stay together.
    _, welded = np.unique(np.round(vertices, 6), axis=0, return_inverse=True)
    welded = welded.reshape(-1)
    count = welded.max() + 1
    edges = welded[np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])]
    edges = edges[edges[:, 0] != edges[:, 1]]
    links = sparse.coo_matrix((np.ones(len(edges)), edges.T), shape=(count, count)).tocsr()
    links = ((links + links.T) > 0).astype(np.float64)
    degree = np.maximum(np.asarray(links.sum(axis=1)), 1)
    result = np.zeros((count, weights.shape[1]))
    result[welded] = weights
    for _ in range(SMOOTHING_PASSES):
        result = 0.5 * result + 0.5 * (links @ result) / degree
    weak = np.argpartition(result, -4, axis=1)[:, :-4]
    np.put_along_axis(result, weak, 0, axis=1)
    result /= np.maximum(result.sum(axis=1, keepdims=True), 1e-10)
    return result[welded].astype(np.float32)


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("mesh", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--no-fingers", action="store_true")
    args = parser.parse_args()
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    # trimesh draws from its own unseeded generator unless told otherwise.
    trimesh.sample.sample_surface = partial(trimesh.sample.sample_surface, seed=SEED)

    PCAE, dataset, normalize, sample_mesh = import_mia(args.source.resolve())
    tree, joint_count = dataset.KINEMATIC_TREE, dataset.JOINTS_NUM

    def load(name: str, **options) -> torch.nn.Module:
        model = PCAE(N=SAMPLES, deterministic=True, output_dim=joint_count, **options)
        return model.load(str(args.weights / name)).to("cuda").eval()

    mesh = trimesh.load(args.mesh, force="mesh", process=False)
    vertices = np.array(mesh.vertices, dtype=np.float32)
    points = torch.from_numpy(sample_mesh(mesh, SAMPLES).astype(np.float32))[None]

    # 1. Rough joints, used to face the character forward and to find the hands.
    centre = normalize(points, keep_ratio=True, recenter=True)
    coarse_model = load("joints_coarse.pth", input_normal=False, predict_bw=False,
                        predict_joints=True, predict_joints_tail=True)
    coarse = coarse_model(centre.transform_points(points).cuda()).joints.cpu()
    del coarse_model
    index = dataset.BONES_IDX_DICT
    heads = coarse[..., :3]
    facing = dataset.get_hips_transform(
        *(heads[:, index[f"mixamorig:{name}"]] for name in ("Hips", "RightUpLeg", "LeftUpLeg")))
    turn = type(centre)(matrix=facing.transpose(-1, -2))
    to_model = centre.compose(turn)
    hands = turn.transform_points(coarse[..., 3:])[0].numpy()[
        [index["mixamorig:LeftHand"], index["mixamorig:RightHand"]]]

    # 2. Final joints and weights from a sample that is dense around the hands.
    mesh.vertices = to_model.transform_points(torch.from_numpy(vertices)[None])[0].numpy()
    points = torch.from_numpy(sample_mesh(
        mesh, SAMPLES, attn_ratio=HAND_SHARE, attn_centers=hands).astype(np.float32))[None]
    scale = normalize(points, keep_ratio=True, recenter=False)
    points = scale.transform_points(points).cuda()
    to_model = to_model.compose(scale)
    model_vertices = to_model.transform_points(torch.from_numpy(vertices)[None])

    joints_model = load("joints.pth", input_normal=False, hierarchical_ratio=HAND_SHARE,
                        kinematic_tree=tree, predict_bw=False, predict_joints=True,
                        predict_joints_tail=True, joints_attn_causal=True)
    joints = joints_model(points).joints.cpu()
    del joints_model
    weight_model = load("bw.pth", input_normal=False, hierarchical_ratio=HAND_SHARE)
    weights = torch.cat([weight_model(points, chunk.cuda()).bw.float().cpu()
                         for chunk in model_vertices.split(VERTEX_CHUNK, dim=1)], dim=1)[0]

    crown = joints[0, index["mixamorig:Head"], 4]
    weights = clean_weights(weights, model_vertices[0, :, 1] >= crown, not args.no_fingers)
    to_file = to_model.inverse()
    np.savez_compressed(
        args.output,
        vertices=vertices,
        heads=to_file.transform_points(joints[..., :3])[0].numpy(),
        tails=to_file.transform_points(joints[..., 3:])[0].numpy(),
        weights=smooth_weights(weights.numpy(), vertices, np.asarray(mesh.faces)),
        fingers=not args.no_fingers,
    )
    print(f"{len(vertices)} vertices, peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
