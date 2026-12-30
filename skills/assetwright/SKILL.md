---
name: assetwright
description: Make game assets on this PC with the assetwright command line tool - textured 3D props, rigged and animated humanoids and creatures (GLB, FBX), sound effects. Use when the user asks for a 3D model, character, creature, prop, rig, game animation or game sound.
---

# Assetwright

Run `E:/Projects/AI-ML/assetwright/.venv/Scripts/assetwright <command>`. Each command prints the file it made. `<command> --help`
has every option, so do not read the tool's code. The one exception is `clip_tools.py`, for animating a creature.

## Order of work

1. **Brief.** Read `library/<asset>/brief.md` if it exists. For a new asset, write one of at most ten lines: what it is
   for, height in metres, look, moves, sounds, and what the user decided. Update it when they decide more. Ask only about what
   changes the result and cannot be guessed.
2. **Picture.** `assetwright image <asset> --kind prop|character|creature --subject "..."`, about 2 minutes. Local
   Z-Image makes one picture by default. For a small local choice set, add `--variants 2` through `--variants 8`; it uses
   consecutive seeds and writes separate sibling assets named `<asset>-01`, `<asset>-02`, and so on. Existing variant
   folders are never overwritten. Counts above 1 cannot be combined with `--file` or outside `--with gpt-image` /
   `--with nano-banana`. Look at each picture against the brief: right object, right number of parts, nothing missing or
   added, clear edges between parts. Each completed variant is published right away, so a later failure leaves the
   earlier ones in place. Scratch files and logs are in the unsuffixed asset's `work/variants-*` folder. If none fits, use an
   outside service only when the user accepts that choice, and say which service drew it. Then show the chosen picture to
   the user and wait for a yes: later steps copy its mistakes and take longer.
3. **Asset.** `assetwright make <asset> --height <metres>`, about 5 to 10 minutes. Look at the preview it names, and at
   `mesh_preview.png` if the shape is wrong.
4. **Report** the file paths and any fault you see. Do not call it good because the command succeeded.

Everything is in `E:/Projects/AI-ML/assetwright/library/<asset>/`. `asset.json` records steps, settings, generated-file hashes and licences.
When a step is rerun, downstream entries are marked outdated and their files stay for inspection; Assetwright refuses to
use stale or missing generated outputs. Hash checks cover generated outputs and their recorded ancestors. A standalone
imported mesh with no generated image or cutout lineage can be edited before direct `rig`, `creature` or `prop`. A successful
run records its new mesh hash, while a change during the run fails. `make` uses strict current checks. Mesh and prop entries
include advisory exact-XYZ-welded topology counts and boundary-group spans. They describe connectivity and do not repair or certify a mesh.

## What to know

- **Scenes:** `--kind surface` draws a wall or floor texture and `--kind effect` draws fire, webs or smoke on black. They stay
  pictures: no `make`. Make the big stonework (pillars, arches, rubble) as props too. Generated props in a hall built from
  plain code look out of place.
- **Who draws:** always Z-Image first; it is free and stays on this PC. The other two send the words to OpenAI or Google
  through the user's own account, so keep private details out of `--subject`, and stop if the user wants
  everything local. No tool is known to be best: judge the picture. Painted dark shadows look good but make lumpy meshes.
- **Pictures:** describe the thing itself; the tool adds pose, view and background. Characters: empty hands, chunky limbs, no
  capes or dangling parts, and narrow sleeves: a wide one gets rigged as the hand. Weapons are separate props. A look is optional: `--style`, or words in the subject.
- **Characters:** add `--clip-set universal-animation-library --clips idle walk ...`. A wrong name lists the right ones. For
  big armour or loose cloth, then run `rig` with the same options plus `--skinning skintokens`.
  Their animations come only from the clip set: `rig` does not read a `clips.py`.
- **Creatures** need four or more legs, or two legs and wings. For wings or a long body add `--wide` to `image`. Ask for
  an open mouth if it must ever open, and for wings spread clear of the body: only parts that are apart in the picture
  can move apart. `mesh_preview.png` shows 0, 90, 180 and 270 degrees, left to right: pass the
  angle that shows the face as `--heading`. They get no animation until you write `library/<asset>/clips.py`; read
  `assetwright/clip_tools.py` for how, and only then. Editing it and rerunning `creature` takes under a minute or two.
- **A bad mesh:** `make --seed 2`. A bad creature skeleton: `creature --seed 2`. After choosing a
  skeleton seed or `--skinning`, rerun `creature` or `rig`, not `make`: `make` redoes that step with the defaults.
- **Sounds:** `assetwright sound <asset> <name> --prompt "..."` makes three takes. Say that you cannot hear them.
- **Film:** `assetwright video <asset>` takes 3 to 5 minutes; make it for the user, not to check your own work.
- **Memory:** run one model at a time. ComfyUI checks RAM before startup, polls while waiting for startup, checks before
  a graph request and polls during graph runs. An observed drop below 4 GiB of available physical RAM stops the managed
  server and fails the step. A brief drop during a request or overlapping cutout can be missed. The floor does not promise
  browser headroom. Local Z-Image has `offload_inactive_models = true` by default; set it to `false` in the `[comfyui]`
  section of `machine.toml` to opt out. The setting applies to local image generation only.
- **Selling:** `assetwright tools` lists licences. Meshes are not cleared for commercial use yet; say so if it matters.

## Saving time and tokens

- Run one command at a time, in the background, and wait for it to finish instead of polling. They queue by themselves.
- Read a log in `work/` only when a command fails, and only its end.
- Open one preview per step, not every file.
