# Setup

Everything below is pinned. Put it anywhere and point `machine.toml` at it.

To let Claude or Codex use the tool, link `skills/assetwright` into their skills folder and change the two paths in its
`SKILL.md` to where you put this repository.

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

## Outside picture services (optional)

`image --with gpt-image` runs `codex`, and `image --with nano-banana` runs `agy`. Install them, sign in, and have them
on PATH; nothing goes in `machine.toml`. Each runs in its own sandbox in the asset's work folder.

## Source folders (side by side)

| Folder | From | Commit | Licence |
|---|---|---|---|
| `src/Make-It-Animatable` | github.com/jasongzy/Make-It-Animatable | `edbe5b8` | MIT |
| `src/SkinTokens` | github.com/VAST-AI-Research/SkinTokens | `273b691` | MIT |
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
| `…/ss_dae/ckpts/decoder_final.pt` | same | `6963e719…` |
| `…/slat_flow_auto/ckpts/denoiser.pt` | same | `7216110a…` |
| `…/slat_dae/ckpts/decoder_final.pt` | same | `26d2f034…` |

## Clips

Unpack `AnimationLibrary_Godot_Standard.glb` from the free
[Universal Animation Library](https://opengameart.org/content/universal-animation-library) (CC0) into
`clips/ual1/`. Any other pack works too: write a file in `clip_sets/` that names its clips and maps its
bones to ours.
