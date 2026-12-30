# Assetwright

Generates 3D assets and sounds for games on your own PC. Describe a prop or a character, or bring a picture,
and get a textured mesh. Characters also get a skeleton, skinning and animation clips. Output is GLB
and FBX, so it is not tied to an engine. Creatures with four or more legs, or two legs and wings, get their own skeleton and clips.

![A dungeon whose stonework, props, weapons and monsters were made with assetwright](docs/comparison/images/dungeon-with.jpg)

**Does it help?** The [comparison](docs/comparison/README.md) shows this dungeon built twice by the same AI, with assetwright and with code only.

```mermaid
flowchart LR
    A["image<br/>Z-Image, GPT-Image, Nano Banana, or your own"] --> B["cutout<br/>BiRefNet"]
    B --> C["mesh<br/>TRELLIS.2"]
    C --> D["rig<br/>Make-It-Animatable + Blender"]
    E["clip set<br/>e.g. CC0 walk, idle, attack"] --> D
    C --> P["prop<br/>real size, on the floor"]
    C --> F["creature<br/>SkinTokens, plus its own clips.py if it has one"]
```

## Use

With Claude or Codex, just ask: `skills/assetwright/SKILL.md` tells them how. By hand, make a picture, look at it, then
make the asset:

```powershell
assetwright image crypt-guard --kind character --subject "a stocky undead guard in rusted plate armour"
assetwright make  crypt-guard --height 1.9 --clip-set universal-animation-library --clips idle walk sword_attack
assetwright video crypt-guard
```

`--kind` is `prop`, `character` or `creature`, and `make` finishes the asset accordingly. Run it again with another
`--seed`, `--height` or clip and only what changed is made again; the last step always is, with the default skeleton. Each step is also a command of its own: `cutout`, `mesh`,
then `prop`, `rig` or `creature`. Two more kinds, `surface` (a wall or floor texture) and `effect` (fire or cobwebs on black), stay
pictures.

Everything lands in `library/crypt-guard/`: `image.png`, `mesh_preview.png` (the model from four sides), then
`prop.glb` and `.fbx` with `prop_preview.png`, or `character.glb`, `.fbx` and `.blend` with `rig_preview.png`, which
shows the rig in motion. `asset.json` records the settings, file hashes and model licences.

If you rerun a step, `asset.json` marks recorded downstream steps as outdated. Their files remain for inspection,
but Assetwright will not use stale or missing generated outputs. Hash checks cover generated outputs and their recorded
ancestors. A standalone imported mesh with no generated image or cutout lineage is a narrow exception. You can edit it
before running `rig`, `creature` or `prop` directly. A successful downstream run records the new mesh hash. A change
while that stage is running fails. `make` uses strict current checks and is not the path for keeping those edits.

Changing a height or a clip keeps a current mesh. When `make` needs a new mesh, it reuses a generated cutout only
if the source image, cutout, BiRefNet model and worker still match. Older generated cutouts without this information
are regenerated once. Running `cutout` directly always removes the background again.

Humanoid and creature rigging keep predictions in the asset's `work/predictions/` folder. Changing clips or height
can reuse verified joints and skin weights. A change to the mesh, predictor, weights, fingers or applicable seed
requires a new prediction for the affected model. Blender still binds, previews and exports the rig. New predictions
enter the cache only after Blender succeeds.

In a video of a non-looping clip, Blender renders the final pose once per camera angle and copies it for the hold
frames. FFmpeg now encodes one frame per scheduled picture at 30 fps, fixing an extra frame that could appear
when it rounded individual picture durations.

New TRELLIS.2 GGUF meshes use NumPy and Numba on the CPU to find which texture pixels each triangle covers
and interpolate their 3D positions. Generation and material sampling still use the GPU. Assetwright blocks
`nvdiffrast` and `nvdiffrec_render` in this worker. Blender makes the previews, so the optional TRELLIS lighting
renderer is unused. This applies to Assetwright's textured mesh export only.

Check `steps.mesh.settings.uv_bake` in `asset.json` for the bake receipt. If `make` reuses an older mesh, it keeps
that mesh's original record. To regenerate from a current cutout, run `assetwright mesh <asset> --detail high --seed 1`
with your chosen detail and seed. Back up the asset folder first if you want to keep the old mesh. Regeneration
replaces the mesh and marks downstream steps outdated.

The mesh and prop entries in `asset.json` include advisory topology statistics: exact-XYZ-welded boundary and
nonmanifold edge counts, collapsed triangles, connected boundary groups and the largest boundary span relative to the
mesh bounds. These numbers describe connectivity; they do not repair the mesh or claim that a boundary is a hole.

### Creatures

```powershell
assetwright image crypt-hound --kind creature --subject "an undead hound with thick legs"
assetwright make  crypt-hound --height 1.0 --heading 90
```

A creature gets a skeleton and skinning, and no animation by default. To animate it, put a `clips.py` in its asset
folder and run `creature` again; `assetwright/clip_tools.py` shows how one is written. It is made for that one
creature, so copy it only to one with a similar body. `creature` runs this file as a program: only use one you trust. `library/` is not in git, so back these files up.

- **Facing:** `--heading` says where the mesh faces. `mesh_preview.png` shows 0, 90, 180 and 270 degrees, left to right:
  use the one that shows the face.
- **A poor skeleton:** try `creature` with another `--seed`; each one gives a different skeleton. From then on
  rerun `creature`, not `make`, which goes back to the default seed.

### Options

- **Your own picture:** `assetwright image my-thing --file photo.png --licence "own work"`
- **More local pictures:** `assetwright image crypt-guard --kind character --subject "..." --variants 4` makes four
  sibling assets named `crypt-guard-01` through `crypt-guard-04`. It uses consecutive seeds starting at `--seed` (1 by
  default). `--variants` defaults to 1, which keeps the usual `crypt-guard` folder and output. Counts above 1 are only
  available for local Z-Image, not `--file` or `--with gpt-image` / `--with nano-banana`. If any target variant folder
  already exists, the request fails without overwriting it. Each image is published as soon as it finishes, so a later
  failure leaves earlier completed variants in place. Scratch files and logs go in the unsuffixed asset's
  `work/variants-*` folder.
- **A better picture:** pictures are drawn by Z-Image on your PC. If none of the local pictures fits, add `--with gpt-image` or
  `--with nano-banana` to `image`. These need the `codex` or `agy` program, signed in to your own account, and send the
  words of the request (never your files) to OpenAI or Google. The rest still runs on your PC.
- **A look:** add `--style dark-fantasy-dungeon`. Styles are optional files in `assetwright/styles/`;
  copy one to add your own.
- **Hands:** use `--no-fingers` for mittens or gauntlets, so each hand moves as one piece.
- **Skinning:** `--skinning skintokens` lets SkinTokens tie a humanoid's mesh to its skeleton instead of
  Make-It-Animatable. It is better on cloth and much better on big armour; the default keeps a plain outline better.
  It does not work with `--no-fingers`.
- **Busy PC:** Assetwright runs one model at a time. The ComfyUI guard checks RAM before startup, polls while waiting
  for startup, checks before a graph request, then polls during graph runs. If it observes less than 4 GiB of available
  physical RAM, it stops the managed server and fails the step. A brief drop while a request is in flight or an overlapping
  cutout is running can be missed. The floor does not promise browser or other application headroom. Local Z-Image uses
  `offload_inactive_models = true` by default. To opt out for local image generation, set it to `false` under `[comfyui]`
  in `machine.toml`; this setting does not change mesh, sound or other stages.

For a character that rigs well, ask for an A-pose with empty hands and a clear gap between arms and
body, and narrow sleeves: hanging ones can be mistaken for hands. Make weapons and shields as separate props.

### Sounds

```powershell
assetwright sound crypt-hound growl --prompt "low wet growl of a large dog, close, dry recording" --seconds 3
```

This writes `library/crypt-hound/sounds/growl_01.wav`, `_02` and `_03`: three takes to pick from, or to alternate in the
game so a repeated sound does not feel copied. The asset name can be new, for sounds that belong to no model.
Name the source, the action and the room, and listen to every take. Styles do not affect sounds.

## Tools

`assetwright tools` shows the same list with what is installed on this PC and which tools limit commercial use.

| Tool | What it does | Used by | Licence |
|---|---|---|---|
| Z-Image | reference picture from words | `image` | Apache-2.0 |
| GPT-Image | picture from words, only when asked for | `image --with gpt-image` | outside service: OpenAI terms of your account |
| Nano Banana | picture from words, only when asked for | `image --with nano-banana` | outside service: Google terms of your account |
| BiRefNet | removes the background | `cutout` | MIT |
| TRELLIS.2 | textured mesh from a picture | `mesh` | TRELLIS.2 weights under MIT, DINOv3 under the Meta DINOv3 License, Assetwright CPU UV bake under Apache-2.0 |
| Make-It-Animatable | humanoid skeleton and skinning | `rig` | code MIT, weights Apache-2.0; trained partly on Mixamo characters |
| SkinTokens | skeleton and skinning for any shape | `rig`, `creature` | MIT, with a GPL folder |
| Stable Audio 3 Medium | sound effects and ambience from words | `sound` | Stability AI Community License: free below USD 1 million yearly revenue, after registering; text encoder under Gemma terms |
| Blender | binding, clips, export and pictures | `mesh`, `prop`, `rig`, `creature`, `video` | GPL; what you make is yours |
| Universal Animation Library | humanoid clips (Quaternius) | `rig` | CC0 |
| ffmpeg | writes films and sound files | `video`, `sound` | LGPL or GPL, depending on the build |

## Install

Needs Windows 11, an NVIDIA GPU with 12 GB minimum, and 100 GB of free disk space while installing.

[docs/SETUP.md](docs/SETUP.md) goes from an empty PC to a first asset, with commands to copy. It installs everything, including ComfyUI
with Z-Image, TRELLIS.2 and Blender, at the exact versions used here, and checks every model against its checksum.

## Licences

assetwright's own code is under the [Apache License 2.0](LICENSE). The models and tools it runs are not part of this repository and keep their own
licences, listed in the table above.

`asset.json` lists what each asset used. Review the input, model and tool terms for each asset before commercial
use. Changing the bake method alone does not establish commercial clearance. Sounds are free to sell with a game only within Stability AI's Community License
(above).
