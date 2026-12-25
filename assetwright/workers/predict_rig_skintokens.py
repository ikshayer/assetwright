"""Predict skin weights, and unless one is given a skeleton of any shape, with SkinTokens (MIT).

Runs in the SkinTokens environment. With --skeleton, a humanoid rig.npz with fingers from
`predict_rig.py`, it writes the same file with new weights. It calls the model directly: upstream's
demo also starts a server that unpickles whatever the network sends it.

usage: predict_rig_skintokens.py <source> <weights folder> <mesh.glb> <out.npz> [--seed N] [--skeleton rig.npz]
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
from assetwright.skinning import without_other_limbs
from assetwright.workers.predict_rig import smooth_weights

RIGGER = "experiments/articulation_xl_quantization_256_token_4/grpo_1400.ckpt"
KIND = "articulation"  # the training set to imitate: objects of any shape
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


def load_model(source: Path, weights: Path):
    """Load the rigger; `weights` holds upstream's experiments/, models/ and configs/ folders."""
    sys.path.insert(0, str(source.resolve()))
    os.chdir(weights)  # the checkpoint refers to its other files by relative path
    use_builtin_attention()
    from src.model.tokenrig import TokenRig

    with torch.device("cuda"):  # much faster than initialising on the CPU first
        return TokenRig.load_from_system_checkpoint(checkpoint_path=RIGGER).to("cuda").eval()


@torch.no_grad()
def predict(model, mesh_path: Path, output: Path, *, seed: int, skeleton_from: Path | None) -> None:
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
                  face_normals=np.array(turned.face_normals), matrix_world=np.eye(4), cls=KIND)
    Transform.parse(**model.transform_config["predict_transform"]).apply(asset)
    item = model.process_fn([ModelInput(asset=asset)])[0]

    # The model works on a centred copy with one uniform scale.
    scale = np.ptp(upright, axis=0).max() / np.ptp(asset.vertices, axis=0).max()
    offset = upright.mean(axis=0) - asset.vertices.mean(axis=0) * scale
    if np.abs(asset.vertices * scale + offset - upright).max() > 1e-4:
        raise SystemExit("the model's input transform is not a plain scale and shift")
    given = prefix = None
    if skeleton_from:
        given = np.load(skeleton_from)
        heads = given["heads"][[skeleton.INDEX[name] for name in LAYOUT]]
        joints = (np.stack([heads[:, 0], -heads[:, 2], heads[:, 1]], axis=1) - offset) / scale
        parents = [LAYOUT.index(parent) if (parent := skeleton.PARENT[name]) else -1
                   for name in LAYOUT]
        prefix = model.tokenizer.tokenize(TokenizeInput(joints=joints, parents=parents, cls=KIND))

    started = time.monotonic()
    result = model.generate(
        vertices=item["vertices"].cuda(), normals=item["normals"].cuda(), cls=KIND,
        skeleton_tokens=prefix, max_length=2048,
        top_k=5, top_p=0.95, temperature=1.0, repetition_penalty=2.0, num_return_sequences=1,
        num_beams=10, do_sample=True)
    found = result.detokenize_output
    print(f"predicted {found.J} joints, class {found.cls}, in {time.monotonic() - started:.0f} s; "
          f"peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
    columns = list(range(found.J))
    if given:
        if list(found.parents) != parents:
            raise SystemExit(f"the model changed the skeleton it was given: {found.parents}")
        columns = [skeleton.INDEX[name] for name in LAYOUT]

    skinned = Asset.from_data(
        vertices=asset.vertices, faces=asset.faces, parents=np.array(found.parents),
        sampled_vertices=item["vertices"].numpy(), joints=found.joints,
        sampled_skin=result.skin_pred.float().cpu().numpy())
    weights = np.zeros((len(vertices), found.J), dtype=np.float32)
    weights[:, columns] = np.clip(skinned.skin, 0, None)
    if given:
        weights = smooth_weights(without_other_limbs(weights, given["weights"]), vertices,
                                 np.asarray(mesh.faces))
    weak = np.argpartition(weights, -4, axis=1)[:, :-4]
    np.put_along_axis(weights, weak, 0, axis=1)
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-10)

    if given:
        np.savez_compressed(output, vertices=vertices, heads=given["heads"], tails=given["tails"],
                            weights=weights, fingers=True)
        return
    joints = found.joints * scale + offset
    heads = np.stack([joints[:, 0], joints[:, 2], -joints[:, 1]], axis=1).astype(np.float32)
    np.savez_compressed(output, vertices=vertices, heads=heads, weights=weights,
                        parents=np.array(found.parents))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("mesh", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--skeleton", type=Path, help="rig.npz whose joints to keep")
    args = parser.parse_args()
    mesh, output = args.mesh.resolve(), args.output.resolve()
    given = args.skeleton.resolve() if args.skeleton else None
    model = load_model(args.source, args.weights)
    predict(model, mesh, output, seed=args.seed, skeleton_from=given)


if __name__ == "__main__":
    main()
