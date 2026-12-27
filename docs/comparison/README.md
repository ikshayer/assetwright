# With and without assetwright

One dungeon, built twice by the same AI (Claude Opus 5.6). The layout, camera, lights and colours are the same. Only the assets differ.

**With assetwright:** pillars, arches, rubble, cart, weapons and monsters are its models, and the walls, floor, fire and cobwebs its pictures.
![The dungeon made with assetwright](images/dungeon-with.jpg)

**Without it:** every shape, texture and flame is written as Blender code, with no generated or downloaded files.
![The same dungeon made with code only](images/dungeon-without.jpg)

**Moving:** the same walk and the same attack, with assetwright on the left ([full size](images/dungeon.mp4)).
![Both dungeons in motion](images/dungeon.webp)

## Piece by piece

Plain grey light, no scene to hide behind. The last row is the one that matters for a game: a GLB file is what an engine loads, and the
code-only pieces arrive there **without their colours**, because those exist only inside Blender.
![Nine pieces: textured, shape only, and saved as GLB](images/pieces.jpg)

| These nine pieces | Without assetwright | With assetwright |
|---|---|---|
| **Saved as GLB** | shape only, no colours | looks the same as in the scene |
| **Triangles, all nine** | 2.46 million | **0.59 million** |
| **Work for the AI** | modelling code for every piece | one sentence and two commands per piece |

The code-only dungeon looks good, and that is a real result: in firelight and with simple shapes, code goes a long way. assetwright pulls
ahead up close, in worn stone, carved mouldings, splintered wood and figures, and wherever the asset has to leave Blender.

**How it was made**

- The 18 new pieces took assetwright 56 minutes on one laptop GPU, one at a time. One of them, a hanging pier, was later taken out of the scene. GPT-Image and Nano Banana drew the pictures; the
  better of the two was kept. [Every sentence, tool and time](dungeon/pieces.json) is listed.
- The monsters, their weapons, the player's hand, the urn, barrels, bones, loose stones and wall torch are assetwright models from earlier work,
  which had more tries. The code-only cart, brazier, urn, bones, mace, enemy shield and enemies come from the ten-asset test below.
- The AI wrote the attack on both sides. The hall itself (walls, vaults, floor slabs) is plain geometry on both sides, wearing each side's own surfaces.
- One script, `ground.py`, wears both sides down: it makes the floor uneven, matches the loose stones and bones to it, and puts dirt and pits on the
  enemies (less on the code-only ones, which were darker to begin with). In the scene, both sides therefore look rougher than the plain pieces above.
- All the light comes from flames: the fire bowl, torches and candles in view, and one torch on the wall behind the player. Nothing bounces off the walls.
- The scene follows a game screenshot the user chose as a target. The light was tuned while looking at the assetwright side, which may favour it.
- `dungeon/` has the scripts. They need the models, which are not in this repository.

# The ten-asset test

An earlier and stricter test: ten assets, twice, from the same written briefs. The [rules](RULES.md) were committed before any asset was made, and
assetwright used only its local picture tool, Z-Image.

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

- One AI, one PC, one style, few assets. "Keeps to the brief" and the remarks on looks are the judgement of the AI that made
  both sides, which is why the blind sheet is there.
- No skilled 3D artist and no bought assets were part of it.
- assetwright's meshes are not cleared for commercial use: see `assetwright tools`.

## Check it yourself

`assets.json` has the briefs. `without/` has the code-only assets with every version, `with/` the commands, prompts, seeds, times and file hashes,
`scene/` what made its pictures, and `dungeon/` the scene at the top. The numbers are in `without/result.json` and `with/result.json`.
