# Setup on a new PC

Follow the steps in order, in **one PowerShell window**, because later steps use the folders set in step 2. Every model and
program is checked against its SHA-256, and every package has the exact version that is known to work.

**You need**

- Windows 11 and an NVIDIA card with 12 GB, with a current driver. This was made on an RTX 5070 Ti laptop card with driver 610.74.
- 100 GB free on one drive while installing.
- 32 GB of system memory is comfortable. A step waits until 3 to 11 GB is free.
- Between one and one and a half hours at 200 Mbit/s, almost all of it waiting. Measured in an empty folder: steps 3 and 4 took 2 minutes, the
  42 GB of step 5 took 32 minutes, step 6 took 8, and step 7 took 32 while sharing the connection with step 5.

## 1. Basic programs

```powershell
winget install --id Git.Git -e
winget install --id astral-sh.uv -e
winget install --id Microsoft.VCRedist.2015+.x64 -e
```

Skip any you have. Then **open a new PowerShell window**, so that it finds them.

## 2. Folders

`$T` holds the models and programs, `$A` this repository. Any drive works, but keep both short and without spaces: some files
inside have very long paths.

```powershell
$T = "C:\ai-tools"
$A = "C:\assetwright"
```

If you close the window later, run these two lines again before continuing.

## 3. assetwright

```powershell
git clone https://github.com/ikshayer/assetwright.git $A
uv venv --python 3.11.13 "$A\.venv"
uv pip install --python "$A\.venv\Scripts\python.exe" -e "$A[dev]"
```

## 4. Source code

Do this before step 5, which puts models inside the TRELLIS folder. TRELLIS gets a ComfyUI of its own because its add-on
changes installed packages. `ComfyUI-GGUF` is not optional: without it, making a mesh fails with a tensor size error.

```powershell
git clone https://github.com/Comfy-Org/ComfyUI.git "$T\trellis\ComfyUI"
git -C "$T\trellis\ComfyUI" checkout -q 1332fabfcc507aa7c548cd5152071ed494c207e8
git clone https://github.com/city96/ComfyUI-GGUF.git "$T\trellis\ComfyUI\custom_nodes\ComfyUI-GGUF"
git -C "$T\trellis\ComfyUI\custom_nodes\ComfyUI-GGUF" checkout -q 6ea2651e7df66d7585f6ffee804b20e92fb38b8a
git clone https://github.com/Aero-Ex/ComfyUI-Trellis2-GGUF.git "$T\trellis\ComfyUI\custom_nodes\ComfyUI-Trellis2-GGUF"
git -C "$T\trellis\ComfyUI\custom_nodes\ComfyUI-Trellis2-GGUF" checkout -q b3b9e951874c5fb5c936566c93b908299be08b2c
git clone https://github.com/jasongzy/Make-It-Animatable.git "$T\src\Make-It-Animatable"
git -C "$T\src\Make-It-Animatable" checkout -q edbe5b8ddda1cc4b45e54b8ccf383a264591de29
git clone https://github.com/VAST-AI-Research/SkinTokens.git "$T\src\SkinTokens"
git -C "$T\src\SkinTokens" checkout -q 273b691d35989d71cd17ff2895fdc735097b92d1
git clone --filter=blob:none --sparse https://github.com/facebookresearch/pytorch3d.git "$T\src\pytorch3d"
git -C "$T\src\pytorch3d" sparse-checkout set pytorch3d/transforms pytorch3d/common
git -C "$T\src\pytorch3d" checkout -q 75ebeeaea0908c5527e7b1e305fbc7681382db47
```

PyTorch3D must stay beside Make-It-Animatable. It needs no build. Do not run SkinTokens' own `demo.py`: it opens an
unprotected server to the network.

## 5. Models and programs

```powershell
& "$A\.venv\Scripts\python.exe" "$A\setup\download.py" $T
```

This fetches what `setup/files.txt` lists: ComfyUI, Blender, ffmpeg, animation clips, and the models of Z-Image, TRELLIS.2,
BiRefNet, Make-It-Animatable, SkinTokens and Stable Audio. It must end with `all files are here and correct`. If it does not,
run it again: it continues where it stopped.

To save time, open a second window, repeat step 2 in it, and run step 7 there meanwhile.

To leave out sound or creatures, name the groups you want after `$T`: `programs z-image trellis rig` is the least that makes
props and characters.

## 6. Unpack

```powershell
& "$env:SystemRoot\System32\tar.exe" -xf "$T\downloads\comfyui.7z" -C $T
& "$env:SystemRoot\System32\tar.exe" -xf "$T\downloads\blender.zip" -C $T
Rename-Item "$T\blender-5.2.0-windows-x64" blender
& "$env:SystemRoot\System32\tar.exe" -xf "$T\downloads\ffmpeg.zip" -C $T
Rename-Item "$T\ffmpeg-8.1.1-full_build" ffmpeg
Expand-Archive "$T\downloads\clips.zip" "$T\downloads\clips"
New-Item -ItemType Directory -Force "$T\clips\ual1" | Out-Null
Copy-Item -LiteralPath "$T\downloads\clips\Animation Library[Standard]\Godot\AnimationLibrary_Godot_Standard.glb" "$T\clips\ual1"
New-Item -ItemType Directory -Force "$T\models\skintokens\configs" | Out-Null
Copy-Item -Recurse -Force "$T\src\SkinTokens\configs\*" "$T\models\skintokens\configs"
```

`downloads` can be deleted afterwards.

## 7. Environments

Each tool gets its own Python, so that they cannot break each other. `--no-deps` is deliberate: the lists in `setup/` are
complete, and nothing may choose a newer version.

### TRELLIS

```powershell
uv venv --python 3.11.9 "$T\trellis\.venv"
uv pip install --python "$T\trellis\.venv\Scripts\python.exe" --no-deps torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python "$T\trellis\.venv\Scripts\python.exe" --no-deps -r "$A\setup\trellis-packages.txt"
$patch = "$T\trellis\ComfyUI\custom_nodes\ComfyUI-Trellis2-GGUF\patch"
Copy-Item "$patch\remeshing.py" "$T\trellis\.venv\Lib\site-packages\cumesh\remeshing.py"
Copy-Item "$patch\flexible_dual_grid.py" "$T\trellis\.venv\Lib\site-packages\o_voxel\convert\flexible_dual_grid.py"
```

**Skip the add-on's own `install.py`.** It selects Linux packages on Windows. Use the pinned list and both patches
above. The list includes checksums for five prebuilt wheels from two GitHub projects.

Assetwright's GGUF mesh worker uses the pinned NumPy and Numba packages for CPU texture rasterization. Leave
`nvdiffrast` and `nvdiffrec-render` out of this installation. Other ComfyUI workflows may still use them, so leave
existing shared environments intact. The worker blocks those imports for its own process.

Keep the source revisions in step 4. The worker checks the hashes of the TRELLIS node and `o_voxel` files it
adapts in memory. If your installation also contains the optional `visualbruno/ComfyUI-Trellis2` node, its checked
files must match commit `b0e84c0f29857a444e8bcb5b9be2ea218e96efd0`. A source mismatch stops the bake.
Restore the pinned versions before retrying, or revalidate the worker against the new sources.

### Background removal and humanoid rigging

```powershell
uv venv --python 3.11.13 "$T\envs\rig"
uv pip install --python "$T\envs\rig\Scripts\python.exe" --no-deps torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python "$T\envs\rig\Scripts\python.exe" --no-deps torch-cluster==1.6.3+pt28cu128 --find-links https://data.pyg.org/whl/torch-2.8.0+cu128.html
uv pip install --python "$T\envs\rig\Scripts\python.exe" --no-deps -r "$A\setup\rig-packages.txt"
```

### Creatures

```powershell
uv venv --python 3.11.13 "$T\envs\creature"
uv pip install --python "$T\envs\creature\Scripts\python.exe" --no-deps torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python "$T\envs\creature\Scripts\python.exe" --no-deps -r "$A\setup\creature-packages.txt"
```

ComfyUI for Z-Image and sound needs nothing more: its download has its own Python. Never install anything into it.

## 8. Settings

This writes `machine.toml` with your two folders in it:

```powershell
$settings = Get-Content "$A\machine.example.toml" -Raw
$settings = $settings.Replace("C:/path/to/assetwright", $A.Replace("\", "/")).Replace("C:/ai-tools", $T.Replace("\", "/"))
Set-Content "$A\machine.toml" $settings -Encoding utf8
& "$A\.venv\Scripts\assetwright.exe" tools
```

Every tool must say `ready`, except GPT-Image and Nano Banana. Those are optional: they need the `codex` and `agy` programs,
installed, on PATH and signed in to your own accounts.

## 9. First asset

```powershell
& "$A\.venv\Scripts\assetwright.exe" image test-barrel --kind prop --subject "an old oak barrel with rusted iron hoops"
& "$A\.venv\Scripts\assetwright.exe" make test-barrel --height 0.9
```

Open `library\test-barrel\image.png` and `prop_preview.png` in `$A`. Check `steps.mesh.settings.uv_bake` in
`library\test-barrel\asset.json` for the CPU bake receipt. To check characters and sound too:

```powershell
& "$A\.venv\Scripts\assetwright.exe" image test-guard --kind character --subject "a stocky castle guard in plain plate armour"
& "$A\.venv\Scripts\assetwright.exe" make test-guard --height 1.8 --clip-set universal-animation-library --clips idle walk
& "$A\.venv\Scripts\assetwright.exe" sound test-barrel knock --prompt "a knock on a hollow wooden barrel, close, dry recording"
```

## 10. Claude or Codex (optional)

Link `skills/assetwright` into their skills folder, and change the two paths in its `SKILL.md` to where this repository is. For
Codex, use `.codex` instead of `.claude`.

```powershell
New-Item -ItemType Directory -Force "$HOME\.claude\skills" | Out-Null
New-Item -ItemType Junction -Path "$HOME\.claude\skills\assetwright" -Target "$A\skills\assetwright"
```

## What comes from where

| Part | Source | Licence |
|---|---|---|
| Z-Image | huggingface.co/Comfy-Org/z_image | Apache-2.0 |
| TRELLIS.2, compressed (GGUF) | huggingface.co/Aero-Ex/Trellis2-GGUF, made from microsoft/TRELLIS.2-4B | MIT |
| DINOv3, used by TRELLIS.2 | huggingface.co/Aero-Ex/Dinov3, a copy of Meta's | Meta DINOv3 License |
| BiRefNet | huggingface.co/ZhengPeng7/BiRefNet | MIT |
| Make-It-Animatable | github.com/jasongzy/Make-It-Animatable | code MIT, weights Apache-2.0 |
| SkinTokens | github.com/VAST-AI-Research/SkinTokens | MIT, with a GPL folder |
| PyTorch3D | github.com/facebookresearch/pytorch3d, `V0.7.8` | BSD |
| Stable Audio 3 Medium | huggingface.co/Comfy-Org/stable-audio-3 | Stability AI Community License; text encoder under Gemma terms |
| Universal Animation Library | [opengameart.org](https://opengameart.org/content/universal-animation-library) | CC0 |

Any other animation pack works too: write a file in `clip_sets/` that names its clips and maps its bones to ours.
