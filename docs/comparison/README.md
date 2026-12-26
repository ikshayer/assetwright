# With and without assetwright

The same AI (Claude Opus 5.6) made the same ten dungeon assets twice from the same written briefs: once by writing Blender code
and nothing else, once with assetwright. The hall, light, camera and positions are the same. The [rules](RULES.md) were
committed before any asset was made.

![The enemies up close, without and with assetwright](images/hall-enemies.jpg)

**Try it blind first:** [ten pairs, sides shuffled](images/blind.jpg), then the [key](blind-key.json).

## What we found

| | Without assetwright | With assetwright |
|---|---|---|
| **Characters** | right parts, but stiff and toy-like | designed look, natural stance |
| **Animation** | written by the AI; the walk floats up to 12 cm, the attack sinks 12 cm | clips from a free (CC0) library fitted to each character; floats up to 6 cm |
| **Skeleton** | 19 bones, no fingers | 52 bones, with fingers |
| **Opened as GLB, as a game engine would** | **colours gone**; they exist only as Blender shaders | looks the same: two texture pictures per model |
| **Triangles per asset, average** | 480,000 | **25,000** |
| **Keeps to the brief** | **10 of 10** | 5 of 10 miss something clear; see below |
| **Four-legged creature** | **has a skeleton**, no animation | no skeleton after three tries |
| **Time for all ten** | **about 9 minutes** | 2 h 15 min on one laptop GPU, redos included |
| **Work for the AI** | about 300 dense lines of code for these ten assets | one description and two commands per asset |

**Use assetwright** for humanoids, sculpted things such as the gargoyle, and anything that must go into a game engine with its textures.
**Plain code is as good or better** for simple, exact shapes: here the urn, the mace and the brazier. It is also much faster.

The missing colours are not a dead end for the code-only side: its shaders could be baked to textures and its meshes reduced. That is
more work, which this test did not include.

## The evidence

### Enemies
![Enemies from two angles, with and without texture](images/enemies.jpg)

### Walk and attack
![The same moments of the walk and the attack](images/attacks.jpg)

### Saved as GLB and opened again
assetwright's files are GLB already, so its two columns are the same file.
![Six assets before and after GLB export](images/export.jpg)

### Props
![Seven props, with and without texture](images/props.jpg)

### The whole hall
![The whole hall from the fixed camera](images/hall-wide.jpg)

## What went wrong with assetwright

- **Rat:** the picture showed it on two legs twice. The one good, four-legged picture became a good model with believable bones, but assetwright could not tell
  its legs apart: the tail curls along the floor to one side and the front paws are raised. This is a known fault, not yet fixed.
  The rat shown is that model, without its skeleton.
- **Mace:** an axe, an axe again, then a hammer. **Urn:** never clay. **Bone pile:** a tower, not a heap, with cloth nobody asked for.
  **Executioner:** an open hood instead of eye holes.
- Smaller slips: the gargoyle is coloured and wears cloth, so it reads as a creature more than as bare stone, and the brazier holds only a little coal.
- The mistakes were already in the pictures, and the model step copied them. [Every attempt](images/attempts.jpg) is kept.

This is why assetwright can now have GPT-Image or Nano Banana redraw a picture that Z-Image got wrong. With the same words, both
drew a proper flanged mace the first time. This was tried after the test and is not part of its results.

![Mace pictures by Z-Image, GPT-Image and Nano Banana](images/other-picture-tools.jpg)

## What this does not show

- One AI, one PC, one style, one scene, ten assets. "Keeps to the brief" and the remarks on looks are the judgement of the AI that made
  both sides, which is why the blind sheet is there.
- No skilled 3D artist and no bought assets were part of it.
- The light was made brighter for both sides after both had been seen; the rules list every such change.
- assetwright's meshes are not cleared for commercial use: see `assetwright tools`.

## Check it yourself

`assets.json` has the briefs. `without/` has the code-only assets with every version, `with/` the commands, prompts, seeds, times and file hashes,
and `scene/` the hall and everything that made these pictures. The numbers are in `without/result.json` and `with/result.json`.
