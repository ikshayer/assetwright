# Assetwright

Generates 3D assets and sounds for games on your own PC. Describe a prop or a character, or bring a picture,
and get a textured mesh. Characters also get a skeleton, skinning and animation clips. Output is GLB
and FBX, so it is not tied to an engine. Creatures with four or more legs get their own skeleton and clips.

```mermaid
flowchart LR
    A["image<br/>Z-Image, or your own"] --> B["cutout<br/>BiRefNet"]
    B --> C["mesh<br/>TRELLIS.2"]
    C --> D["rig<br/>Make-It-Animatable + Blender"]
    E["clip set<br/>e.g. CC0 walk, idle, attack"] --> D
    C --> F["creature<br/>SkinTokens, plus its own clips.py if it has one"]
```

## Use

```powershell
assetwright image  crypt-guard --kind character --subject "a stocky undead guard in rusted plate armour"
assetwright cutout crypt-guard
assetwright mesh   crypt-guard
assetwright rig    crypt-guard --clip-set universal-animation-library --clips idle walk sword_attack
assetwright video  crypt-guard
```

Everything lands in `library/crypt-guard/`. Look at each result before running the next step:
`image.png`, `cutout.png`, `mesh.glb`, then `character.glb`, `character.fbx`, `character.blend` and
`rig_preview.png`, which shows the rig in motion. `animation.mp4` plays every clip. `asset.json` records the settings, file hashes and model licences.

### Creatures

```powershell
assetwright image    crypt-hound --kind creature --subject "an undead hound with thick legs"
assetwright cutout   crypt-hound
assetwright mesh     crypt-hound
assetwright creature crypt-hound --heading 90
assetwright video    crypt-hound
```

A creature gets a skeleton and skinning, and no animation by default. To animate it, put a `clips.py` in its asset
folder and run `creature` again; `assetwright/clip_tools.py` shows how one is written. It is made for that one
creature, so copy it only to one with a similar body. `creature` runs this file as a program: only use one you trust. `library/` is not in git, so back these files up.

- **Facing:** `--heading` says where the mesh faces: 0 is towards the front view, 90 is its left. Check `rig_preview.png`:
  the first picture should show the face.
- **A poor skeleton:** try another `--seed`; each one gives a different skeleton.

### Options

- **Your own picture:** `assetwright image my-thing --file photo.png --licence "own work"`
- **A look:** add `--style dark-fantasy-dungeon`. Styles are optional files in `assetwright/styles/`;
  copy one to add your own.
- **Hands:** use `--no-fingers` for mittens or gauntlets, so each hand moves as one piece.
- **Skinning:** `--skinning skintokens` lets SkinTokens tie a humanoid's mesh to its skeleton instead of
  Make-It-Animatable. It is better on cloth and raised shoulder plates; the default keeps wide shoulders better.
  It does not work with `--no-fingers`.
- **Busy PC:** a step waits, and says so, until enough GPU and system memory is free.

For a character that rigs well, ask for an A-pose with empty hands and a clear gap between arms and
body. Make weapons and shields as separate props.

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
| BiRefNet | removes the background | `cutout` | MIT |
| TRELLIS.2 | textured mesh from a picture | `mesh` | MIT; DINOv3 under Meta's licence; nvdiffrast research and evaluation only |
| Make-It-Animatable | humanoid skeleton and skinning | `rig` | code MIT, weights Apache-2.0; trained partly on Mixamo characters |
| SkinTokens | skeleton and skinning for any shape | `rig`, `creature` | MIT, with a GPL folder |
| Stable Audio 3 Medium | sound effects and ambience from words | `sound` | Stability AI Community License: free below USD 1 million yearly revenue, after registering; text encoder under Gemma terms |
| Blender | binding, clips, export and filming | `rig`, `creature`, `video` | GPL; what you make is yours |
| Universal Animation Library | humanoid clips (Quaternius) | `rig` | CC0 |
| ffmpeg | writes films and sound files | `video`, `sound` | LGPL or GPL, depending on the build |
| AniGen | picture to rigged mesh in one go | experiment | code MIT; needs nvdiffrast and DSINE, both restrictive |
| UniMate | animation from a text prompt | experiment | code MIT; weights CC BY-NC 4.0, non-commercial |

## Install

Needs Windows, an NVIDIA GPU with 12 GB, Blender 5.2, and working ComfyUI (Z-Image) and TRELLIS.2 GGUF
installs.

```powershell
uv venv --python 3.11 .venv
uv pip install --python .venv/Scripts/python.exe -e ".[dev]"
copy machine.example.toml machine.toml   # then edit the paths
```

`docs/SETUP.md` covers the rigging environment, model weights and the clip pack.

## Licences

`asset.json` lists what each asset used. Sounds are free to sell with a game only within Stability AI's Community License
(above). One part of the model pipeline is not cleared for commercial use: TRELLIS's texture
baking runs on NVIDIA's nvdiffrast, which is licensed for research and evaluation only. Background
removal uses BiRefNet (MIT) instead of TRELLIS's usual BRIA model, which is non-commercial.
