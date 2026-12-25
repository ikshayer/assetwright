# Setup

Everything below is pinned. Put it anywhere and point `machine.toml` at it; this PC uses
`E:/AI/assetwright`.

## Rig environment (background removal and auto-rigging)

```powershell
uv venv --python 3.11 envs/rig
uv pip install --python envs/rig/Scripts/python.exe torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python envs/rig/Scripts/python.exe torch-cluster -f https://data.pyg.org/whl/torch-2.8.0+cu128.html
uv pip install --python envs/rig/Scripts/python.exe "numpy<2.3" einops timm trimesh scipy shapely plyfile tqdm pillow transformers==4.51.3 kornia safetensors
```

## Creature environment (SkinTokens)

```powershell
uv venv --python 3.11 envs/skintokens
uv pip install --python envs/skintokens/Scripts/python.exe torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python envs/skintokens/Scripts/python.exe transformers==4.57.3 diffusers==0.35.2 python-box einops omegaconf lightning addict fast-simplification trimesh open3d "numpy<2.3" scipy huggingface_hub accelerate requests
```

`skintokens_weights` is a folder holding the two checkpoints below, plus `configs/` copied from the source and
`models/Qwen3-0.6B/config.json`. Do not run upstream's `demo.py`: it opens an unprotected server to the network.

## Stable Audio 3 Medium (sound)

Runs in the ComfyUI that makes the images. `sound_weights` is a folder with these two files from
huggingface.co/Comfy-Org/stable-audio-3 at `75aad883`:

| File | SHA-256 |
|---|---|
| `checkpoints/stable_audio_3_medium.safetensors` (9.2 GB) | `48d9c65e290e7bcd5194e0633bfc2424a59ee9683f5c2d58762d997b7d8ce0b5` |
| `text_encoders/t5gemma_b_b_ul2.safetensors` (1.2 GB) | `1e1eba25be8872edb0d3c6335c6658fd6388e7b14b60da6e454e404cfcd8150e` |

On this PC they are hard links to the copies under Shotwright's `_work`: no extra space, and they survive that folder's
deletion.

## AniGen environment (experiment, no command uses it yet)

`envs/anigen`: Python 3.11, torch 2.8.0+cu128, and upstream's `requirements.txt` (`numpy<2`), plus psutil. nvdiffrast was
copied from the ComfyUI TRELLIS environment. spconv, FlashAttention and PyTorch3D are replaced by
`workers/anigen_shims`. Do not run upstream's `app.py`: it serves the model over the network.

```powershell
envs/anigen/Scripts/python.exe <repo>/assetwright/workers/generate_rigged_anigen.py src/AniGen models/anigen src/hub <cutout.png> <output folder>
```

## UniMate environments (experiment, no command uses it yet)

`envs/unimate`, Python 3.10: torch 2.8.0 and torchvision 0.23.0 from the cu128 index (upstream pins cu124, which does
not support RTX 50 cards), then the other pins in its `requirements.txt` except `bpy`, `openai` and `google-genai`.
`envs/unimate-blender`, Python 3.11: `bpy==4.2.23`, `numpy==1.26.4`, scipy, loguru, tqdm, matplotlib, imageio, pillow,
einops. Both also need `Motion` from github.com/inbar-2344/Motion at `ac236251`, with `setuptools<81` and
`--no-build-isolation`.

Set `PYTHONPATH` to `src/UniMate`. Sample from `models/hf`, so that `google/flan-t5-base` is found there and nothing is
downloaded. Label joints with `--annotate rule` and correct `annotation.json` by hand: the default sends the bone names
to an online LLM if an API key is set.

## Source folders (side by side)

| Folder | From | Commit | Licence |
|---|---|---|---|
| `src/Make-It-Animatable` | github.com/jasongzy/Make-It-Animatable | `edbe5b8` | MIT |
| `src/SkinTokens` | github.com/VAST-AI-Research/SkinTokens | `273b691` | MIT |
| `src/AniGen` | github.com/VAST-AI-Research/AniGen | `c49db3d` | MIT, with restricted parts |
| `src/hub/hugoycj_DSINE-hub_main` | github.com/hugoycj/DSINE-hub | `a6b7d25` | Imperial College, restrictive |
| `src/UniMate` | github.com/Friedrich-M/UniMate | `b78c780` | MIT, weights non-commercial |
| `src/pytorch3d` | github.com/facebookresearch/pytorch3d, tag `V0.7.8` | `75ebeea` | BSD |

Only PyTorch3D's pure-Python `transforms` and `common` are used, so it needs no build. A sparse checkout
of those two folders is enough.

## Weights

| File | From | SHA-256 |
|---|---|---|
| `models/BiRefNet/` (config, two .py files, `model.safetensors`) | huggingface.co/ZhengPeng7/BiRefNet at `ee8863f3` | `9ab37426…` |
| `models/make-it-animatable/bw.pth` | huggingface.co/jasongzy/Make-It-Animatable at `ca0daf6c`, `output/best/new/` | `8ff6abc9…` |
| `…/joints.pth` | same | `595587ab…` |
| `…/joints_coarse.pth` | same | `389e18f9…` |
| `models/skintokens/experiments/articulation_xl_quantization_256_token_4/grpo_1400.ckpt` | huggingface.co/VAST-AI/SkinTokens at `79736cad` | `f4e4706a…` |
| `…/skin_vae_2_10_32768/last.ckpt` | same | `4843f49e…` |
| `models/anigen/ckpts/anigen/ss_flow_solo/ckpts/denoiser.pt` | huggingface.co/VAST-AI/AniGen at `53af954e` | `37aba260…` |
| `…/ss_dae/ckpts/decoder_final.pt` | same | `6963e719…` |
| `…/slat_flow_auto/ckpts/denoiser.pt` | same | `7216110a…` |
| `…/slat_dae/ckpts/decoder_final.pt` | same | `26d2f034…` |
| `models/anigen/ckpts/dinov2/` (source and `dinov2_vitl14_reg4_pretrain.pth`) | same | `36e4deff…` |
| `models/anigen/ckpts/dsine/dsine.pt` | same | `629472c6…` |
| `models/unimate/unimate_uniml3d_f60_v3/` (config, stats, `checkpoint_step_150000.pt`) | huggingface.co/Linzhan/UniMate at `12bbb516` | `f991ddd8…` |
| `models/hf/google/flan-t5-base/` | huggingface.co/google/flan-t5-base at `7bcac572` | `1dfb70af…` |

## Clips

Unpack `AnimationLibrary_Godot_Standard.glb` from the free
[Universal Animation Library](https://opengameart.org/content/universal-animation-library) (CC0) into
`clips/ual1/`. Any other pack works too: write a file in `clip_sets/` that names its clips and maps its
bones to ours.
