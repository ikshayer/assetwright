# Assetwright

Generates game-ready 3D assets on this PC: props, rigged humanoids and creatures, and animation clips.
This file is for any agent working on the code. `README.md` covers use.

## What matters

- **Engine-neutral.** Output is GLB and FBX in metres, feet on the ground, facing forward, with
  one standard skeleton for humanoids (`assetwright/skeleton.py`); a creature's is its own. Do not add engine-specific behaviour to a stage.
- **Styles are optional.** A look lives in `assetwright/styles/*.toml` and applies only when a
  request names it. Never put style words into a default prompt, a budget or a check.
- **No built-in animations.** A creature's clips are asset content: `library/<asset>/clips.py`. Read one only when
  working on that creature, and never move one into the package. Humanoids get theirs from `clip_sets/`; `rig` reads no `clips.py`.
- **Every stage stands alone.** It reads files from the asset folder, writes files back, and records
  settings, model licences and hashes in `asset.json`. Any stage can be rerun; that marks the
  later ones as out of date. A picture made elsewhere can start the chain.
- **Look at the result before running the next stage.** Previews exist for that. A passing
  number does not mean the asset looks right.
- **Record licences, including awkward ones.** If a component restricts commercial use, say so in
  its entry in `tools.py`, which `asset.json` copies.

## Code map

| File | Owns |
|---|---|
| `pipeline.py` | the stages, in order |
| `cli.py` | command line |
| `skills/assetwright/` | how an AI uses the tool; linked into Claude's and Codex's skill folders |
| `tools.py` | every tool used: what it does, which command, licence |
| `prompts.py`, `styles/` | reference-image prompts; optional looks |
| `outside.py` | pictures from GPT-Image or Nano Banana, through the user's own `codex` or `agy` program |
| `graphs.py`, `comfy.py` | ComfyUI graphs; running a private ComfyUI for one job |
| `skeleton.py` | bone names and hierarchy, shared by every rig and clip |
| `skinning.py` | repairs predicted skin weights (numpy only) |
| `creature_motion.py` | finds a creature's legs, wings, spine, head, jaw and tail; poses them (numpy only) |
| `clip_tools.py` | what a creature's own `clips.py` is written with: tracks, steps, settling |
| `workers/` | scripts that run in another interpreter (rig environment or Blender) |
| `clip_sets/` | which clips an animation file has and how its bones map to ours |
| `setup/` | exact package versions, the download list with checksums, and its downloader; `docs/SETUP.md` uses them. Change a version only together with a real run |
| `library.py`, `process.py`, `config.py` | asset records, child processes, paths on this PC |
| `resources.py` | makes a step wait its turn, and for free GPU and system memory |
| `sheet.py` | tiles preview pictures into one |
| `docs/comparison/` | proof for the README, not part of the tool: leave it out of searches and never copy its style. `dungeon/` is the current scene, the rest an older test |

## This PC

- 12 GB GPU: run one model at a time. Every stage starts its model, uses it and exits.
- The ComfyUI, TRELLIS, Make-It-Animatable and SkinTokens folders in `machine.toml` belong to other tools or
  upstream projects. Never install into them or edit them.
- Blender is 5.2, engine id `BLENDER_EEVEE`.

If `docs/FINDINGS.md` exists, it holds measured results and dead ends: search it before repeating an experiment, and add to
it when a run teaches something. It is private and stays out of git.

## Checks

`.venv/Scripts/ruff check .` and `.venv/Scripts/python -m pytest` need no GPU. Changes to a worker
or graph also need a real run, because the tests cannot see those. Judge a clip from frames 1 to 3 apart around its
fast moments and from the film: stretch numbers miss a paw that rolls over or a tail that cuts through the body.
