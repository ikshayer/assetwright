"""Predict a humanoid skeleton and skin weights with SkinTokens / TokenRig (MIT).

Runs in the SkinTokens environment and writes the same rig.npz as `predict_rig.py`. It calls the
model directly: upstream's demo also starts a server that unpickles whatever the network sends it.

usage: predict_rig_skintokens.py <source> <weights folder> <mesh.glb> <out.npz>
           [--beams N] [--seed N] [--kind articulation|vroid] [--smooth]
           [--skeleton rig.npz | --any-shape]
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import trimesh
from transformers import AutoModelForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from assetwright import skeleton
from assetwright.workers.predict_rig import smooth_weights

RIGGER = "experiments/articulation_xl_quantization_256_token_4/grpo_1400.ckpt"
_BODY = ("hips", "spine.001", "spine.002", "spine.003", "neck", "head",
         *(f"{bone}.{side}" for side in "LR" for bone in ("shoulder", "upper_arm", "forearm", "hand")),
         *(f"{bone}.{side}" for side in "LR" for bone in ("thigh", "shin", "foot", "toe")))
_HANDS = tuple(f"{finger}.{joint:02d}.{side}"
               for side, fingers in (("L", ("thumb", "index", "middle", "ring", "pinky")),
                                     ("R", ("index", "thumb", "middle", "ring", "pinky")))
               for finger in fingers for joint in (1, 2, 3))
#: Our name for each joint of the model's humanoid layout, in its order (its Mixamo and VRoid
#: layouts agree, right thumb after right index included).
LAYOUT = _BODY + _HANDS


def use_builtin_attention() -> None:
    """FlashAttention has no Windows build; PyTorch's own attention computes the same thing."""
    def attention(q, k, v):
        out = F.scaled_dot_product_attention(*(x.transpose(1, 2) for x in (q, k, v)))
        return out.transpose(1, 2), None

    module = types.ModuleType("flash_attn_interface")
    module.flash_attn_func = attention
    sys.modules["flash_attn_interface"] = module
    original = AutoModelForCausalLM.from_config

    def from_config(*args, **kwargs):
        return original(*args, **{**kwargs, "attn_implementation": "sdpa"})

    AutoModelForCausalLM.from_config = from_config


def bone_tails(heads: np.ndarray, present: set[str]) -> np.ndarray:
    """The model gives joints only: end each bone at its next joint, and extend the last ones."""
    children = {name: [n for n, parent in skeleton.BONES if parent == name and n in present]
                for name in skeleton.NAMES}
    follow = {"hips": "spine.001", "spine.003": "neck",
              "hand.L": "middle.01.L", "hand.R": "middle.01.R"}
    tails = heads.copy()
    for i, name in enumerate(skeleton.NAMES):
        if name not in present:
            continue
        if children[name]:
            tails[i] = heads[skeleton.INDEX[follow.get(name, children[name][0])]]
        else:
            tails[i] = heads[i] + 0.6 * (heads[i] - heads[skeleton.INDEX[skeleton.PARENT[name]]])
    return tails


def humanoid_bones(parents: list[int]) -> tuple[str, ...]:
    """Our names for a predicted humanoid: the body alone, or the body with fingers."""
    names = LAYOUT[:len(parents)] if len(parents) in (len(_BODY), len(LAYOUT)) else ()
    found = [names[p] if p >= 0 else None for p in parents] if names else None
    if found != [skeleton.PARENT[name] for name in names]:
        raise SystemExit(f"not a humanoid skeleton: {len(parents)} joints, parents {parents}")
    return names


def load_model(source: Path, weights: Path):
    """Load the rigger; `weights` holds upstream's experiments/, models/ and configs/ folders."""
    sys.path.insert(0, str(source.resolve()))
    os.chdir(weights)  # the checkpoint refers to its other files by relative path
    use_builtin_attention()
    from src.model.tokenrig import TokenRig

    with torch.device("cuda"):  # much faster than initialising on the CPU first
        return TokenRig.load_from_system_checkpoint(checkpoint_path=RIGGER).to("cuda").eval()


@torch.no_grad()
def predict(model, mesh_path: Path, output: Path, *, beams: int = 10, seed: int = 0,
            kind: str = "articulation", smooth: bool = False, skeleton_from: Path | None = None,
            any_shape: bool = False) -> None:
    """`kind` is the training set to imitate: "articulation" (any shape) or "vroid" (with fingers).

    With `skeleton_from`, a rig.npz with fingers, keep its joints and predict only the weights.
    With `any_shape`, accept whatever skeleton comes back and save its parents too.
    """
    from src.data.transform import Transform
    from src.model.spec import ModelInput
    from src.rig_package.info.asset import Asset
    from src.tokenizer.spec import TokenizeInput

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    mesh = trimesh.load(mesh_path, force="mesh", process=False)
    vertices = np.array(mesh.vertices, dtype=np.float32)
    upright = np.stack([vertices[:, 0], -vertices[:, 2], vertices[:, 1]], axis=1)  # model is Z-up
    turned = trimesh.Trimesh(upright, mesh.faces, process=False)
    asset = Asset(vertices=upright.copy(), faces=np.array(mesh.faces),
                  vertex_normals=np.array(turned.vertex_normals),
                  face_normals=np.array(turned.face_normals), matrix_world=np.eye(4), cls=kind)
    Transform.parse(**model.transform_config["predict_transform"]).apply(asset)
    item = model.process_fn([ModelInput(asset=asset)])[0]

    # The model works on a centred copy with one uniform scale.
    scale = np.ptp(upright, axis=0).max() / np.ptp(asset.vertices, axis=0).max()
    offset = upright.mean(axis=0) - asset.vertices.mean(axis=0) * scale
    if np.abs(asset.vertices * scale + offset - upright).max() > 1e-4:
        raise SystemExit("the model's input transform is not a plain scale and shift")
    given = prefix = None
    if skeleton_from is not None:
        given = np.load(skeleton_from)
        heads = given["heads"][[skeleton.INDEX[name] for name in LAYOUT]]
        joints = (np.stack([heads[:, 0], -heads[:, 2], heads[:, 1]], axis=1) - offset) / scale
        parents = [LAYOUT.index(parent) if (parent := skeleton.PARENT[name]) else -1
                   for name in LAYOUT]
        prefix = model.tokenizer.tokenize(TokenizeInput(joints=joints, parents=parents, cls=kind))

    started = time.monotonic()
    result = model.generate(
        vertices=item["vertices"].cuda(), normals=item["normals"].cuda(), cls=kind,
        skeleton_tokens=prefix, max_length=2048,
        top_k=5, top_p=0.95, temperature=1.0, repetition_penalty=2.0, num_return_sequences=1,
        num_beams=beams, do_sample=True)
    found = result.detokenize_output
    print(f"predicted {found.J} joints, class {found.cls}, in {time.monotonic() - started:.0f} s; "
          f"peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
    if any_shape:
        names, columns, total = (), list(range(found.J)), found.J
    else:
        names, total = humanoid_bones(found.parents), len(skeleton.NAMES)
        columns = [skeleton.INDEX[name] for name in names]

    skinned = Asset.from_data(
        vertices=asset.vertices, faces=asset.faces, parents=np.array(found.parents),
        sampled_vertices=item["vertices"].numpy(), joints=found.joints,
        sampled_skin=result.skin_pred.float().cpu().numpy())
    weights = np.zeros((len(vertices), total), dtype=np.float32)
    weights[:, columns] = np.clip(skinned.skin, 0, None)
    if smooth:
        weights = smooth_weights(weights / np.maximum(weights.sum(1, keepdims=True), 1e-10),
                                 vertices, np.asarray(mesh.faces))
    weak = np.argpartition(weights, -4, axis=1)[:, :-4]
    np.put_along_axis(weights, weak, 0, axis=1)
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-10)

    if given is not None:
        np.savez_compressed(output, vertices=vertices, heads=given["heads"], tails=given["tails"],
                            weights=weights, fingers=True)
        return
    joints = np.zeros((total, 3))
    joints[columns] = found.joints * scale + offset
    heads = np.stack([joints[:, 0], joints[:, 2], -joints[:, 1]], axis=1).astype(np.float32)
    if any_shape:
        np.savez_compressed(output, vertices=vertices, heads=heads, weights=weights,
                            parents=np.array(found.parents))
        return
    np.savez_compressed(output, vertices=vertices, heads=heads, weights=weights,
                        tails=bone_tails(heads, set(names)), fingers=len(names) == len(LAYOUT))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("mesh", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--beams", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--kind", choices=("articulation", "vroid"), default="articulation")
    parser.add_argument("--smooth", action="store_true")
    parser.add_argument("--any-shape", action="store_true", help="accept a non-humanoid skeleton")
    parser.add_argument("--skeleton", type=Path, help="rig.npz whose joints to keep")
    args = parser.parse_args()
    mesh, output = args.mesh.resolve(), args.output.resolve()
    if args.skeleton and args.any_shape:
        parser.error("--skeleton and --any-shape do not go together")
    given = args.skeleton.resolve() if args.skeleton else None
    model = load_model(args.source, args.weights)
    predict(model, mesh, output, beams=args.beams, seed=args.seed, kind=args.kind,
            smooth=args.smooth, skeleton_from=given,
            any_shape=args.any_shape)


if __name__ == "__main__":
    main()
