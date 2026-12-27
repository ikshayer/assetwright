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
- **A better picture:** pictures are drawn by Z-Image on your PC. If one is wrong, add `--with gpt-image` or
  `--with nano-banana` to `image`. These need the `codex` or `agy` program, signed in to your own account, and send the
  words of the request (never your files) to OpenAI or Google. The rest still runs on your PC.
- **A look:** add `--style dark-fantasy-dungeon`. Styles are optional files in `assetwright/styles/`;
  copy one to add your own.
- **Hands:** use `--no-fingers` for mittens or gauntlets, so each hand moves as one piece.
- **Skinning:** `--skinning skintokens` lets SkinTokens tie a humanoid's mesh to its skeleton instead of
  Make-It-Animatable. It is better on cloth and much better on big armour; the default keeps a plain outline better.
  It does not work with `--no-fingers`.
- **Busy PC:** a step waits, and says so, until enough GPU and system memory is free.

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
| TRELLIS.2 | textured mesh from a picture | `mesh` | MIT; DINOv3 under Meta's licence; nvdiffrast research and evaluation only |
| Make-It-Animatable | humanoid skeleton and skinning | `rig` | code MIT, weights Apache-2.0; trained partly on Mixamo characters |
| SkinTokens | skeleton and skinning for any shape | `rig`, `creature` | MIT, with a GPL folder |
| Stable Audio 3 Medium | sound effects and ambience from words | `sound` | Stability AI Community License: free below USD 1 million yearly revenue, after registering; text encoder under Gemma terms |
| Blender | binding, clips, export and pictures | `mesh`, `prop`, `rig`, `creature`, `video` | GPL; what you make is yours |
| Universal Animation Library | humanoid clips (Quaternius) | `rig` | CC0 |
| ffmpeg | writes films and sound files | `video`, `sound` | LGPL or GPL, depending on the build |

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

assetwright's own code is under the [Apache License 2.0](LICENSE). The models and tools it runs are not part of this repository and keep their own
licences, listed in the table above.

`asset.json` lists what each asset used. Sounds are free to sell with a game only within Stability AI's Community License
(above). One part of the model pipeline is not cleared for commercial use: TRELLIS's texture
baking runs on NVIDIA's nvdiffrast, which is licensed for research and evaluation only. Background
removal uses BiRefNet (MIT) instead of TRELLIS's usual BRIA model, which is non-commercial.
