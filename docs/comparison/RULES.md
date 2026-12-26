# With and without assetwright: the rules

Written and committed before any asset was made. Two versions of one dungeon hall, each with the same ten assets.

**Shared, and locked first:** the hall itself, lights, camera, colour treatment, and where each asset stands, how tall it is
and which way it faces. These are written by hand in Blender and are not assetwright's work.

**Same for both sides:** the briefs in [`assets.json`](assets.json), word for word, and the same AI model (Claude Opus 5.6)
doing the work.

**With assetwright:** only its own commands, `image` and then `make`, with the `dark-fantasy-dungeon` style. No mesh, texture or
skeleton is repaired by hand. The first run uses the default seed and nobody looks at the pictures in between.

**Without assetwright:** Blender and Python code only. No generated or downloaded models, pictures or animations.

**Fairness**

1. The code-only version is finished and locked, with file hashes, before anyone looks at assetwright's results.
2. After its first try, each side may redo an asset at most twice. Every attempt is kept and counted.
3. Time is recorded for each asset on both sides.
4. The code-only side gets no worse light, position or size than the other.
5. Results are shown as they are, including failures and assets where code did better.

**Proof to publish:** both scenes from the same camera; every asset side by side in plain light, with and without
its texture; characters moving; a table of time, attempts, triangles, bones and clips; all prompts, code and logs; and a
blind sheet with the sides shuffled, so people can choose before they see the key.

**Limits to state:** one model, one PC, one scene and one style. A skilled 3D artist or bought assets are not part of the test.
