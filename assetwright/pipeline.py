"""The stages: image -> cutout -> mesh -> prop or rig -> video, and sound. Each one reads and writes files in the asset folder."""

from __future__ import annotations

import json
import os
import re
import shutil
import time
import tomllib
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from pathlib import Path

from PIL import Image

from assetwright import graphs, outside, tools
from assetwright.comfy import ComfyServer
from assetwright.config import REPO, Machine
from assetwright.library import Asset, AssetError, sha256
from assetwright.predictions import Prediction, cutout_settings
from assetwright.process import WorkerError, run_worker
from assetwright.prompts import compose_prompt
from assetwright.resources import wait_for_room
from assetwright.sheet import contact_sheet
from assetwright.skeleton import FPS

WORKERS = Path(__file__).parent / "workers"
CLIP_SETS = REPO / "clip_sets"
# Stable Audio often ends a sound early and pads it with silence; keep a tenth of a second of that.
TRIM_END = "areverse,silenceremove=start_periods=1:start_threshold=-50dB:start_silence=0.1,areverse"
FILMS_AT_ONCE = 3  # posing the skeleton keeps one CPU core busy per film; the GPU mostly waits

Z_IMAGE = tools.Z_IMAGE.licences
BIREFNET = tools.BIREFNET.licences
TRELLIS = tools.TRELLIS.licences
SKINTOKENS = tools.SKINTOKENS.licences
MIA = tools.MIA.licences
STABLE_AUDIO = tools.STABLE_AUDIO.licences


def make_image(machine: Machine, asset: Asset, subject: str, *, kind: str, style: str | None = None,
               seed: int = 1, width: int = 1024, height: int = 1280,
               variants: int = 1) -> Path | list[Path]:
    if not subject.strip():
        raise AssetError("--subject is empty")
    if type(variants) is not int or not 1 <= variants <= 8:
        raise AssetError("--variants must be from 1 to 8")
    max_seed = (1 << 64) - 1  # ComfyUI KSampler accepts unsigned 64-bit seeds.
    if type(seed) is not int or seed < 0 or seed + variants - 1 > max_seed:
        raise AssetError(f"--seed must let all requested variants stay from 0 to {max_seed}")
    destinations = ([asset] if variants == 1 else
                    [Asset(asset.path.parent, f"{asset.name}-{index:02d}")
                     for index in range(1, variants + 1)])
    if variants > 1:
        existing = [item.path for item in destinations if item.path.exists()]
        if existing:
            raise AssetError("variant assets already exist; refusing to overwrite: "
                             + ", ".join(str(path) for path in existing))

    prompt = compose_prompt(subject, kind=kind, style=style)
    offload = getattr(machine, "offload_inactive_models", True)
    if type(offload) is not bool:
        raise AssetError("machine.offload_inactive_models must be a bool")
    wait_for_room("image")
    if variants > 1:
        existing = [item.path for item in destinations if item.path.exists()]
        if existing:
            raise AssetError("variant assets appeared while waiting; refusing to overwrite: "
                             + ", ".join(str(path) for path in existing))
    work = asset.work("image" if variants == 1 else "variants")
    staged = destinations if variants == 1 else [Asset(work, item.name) for item in destinations]
    started = time.monotonic()
    models = {name: machine.image_weights / name
              for name in ("diffusion_models", "text_encoders", "vae")}
    targets: list[Path] = []
    with ComfyServer(machine.comfy_python, machine.comfy_main, work, models=models,
                     offload_inactive_models=offload) as server:
        for index, (stage_asset, destination) in enumerate(zip(staged, destinations, strict=True)):
            variant_seed = seed + index
            prefix = "image" if variants == 1 else destination.name
            graph = graphs.image_graph(prompt, seed=variant_seed, width=width, height=height)
            graph["save"]["inputs"]["filename_prefix"] = prefix
            variant_started = started if index == 0 else time.monotonic()
            made = server.run(graph)
            pngs = [path for path in made if path.suffix.lower() == ".png"]
            expected = [path for path in pngs if path.name.startswith(f"{prefix}_")]
            if len(pngs) != 1 or len(expected) != 1:
                raise AssetError(f"expected exactly one {prefix}_*.png from Z-Image, got "
                                 f"{[path.name for path in pngs]}")
            try:
                with Image.open(expected[0]) as picture:
                    image_format = picture.format
                    picture.verify()
            except (OSError, SyntaxError) as exc:
                raise AssetError(f"Z-Image output {expected[0]} is not a readable PNG: {exc}") from exc
            if image_format != "PNG":
                raise AssetError(f"Z-Image output {expected[0]} has format {image_format!r}, not PNG")
            target = stage_asset.path / "image.png"
            installed = stage_asset.install({target: expected[0]})
            settings = {
                "subject": subject, "kind": kind, "style": style, "prompt": prompt,
                "seed": variant_seed, "size": [width, height],
                "offload_inactive_models": offload,
            }
            if variants > 1:
                settings.update({"variants": variants, "variant_index": index + 1})
            stage_asset.finish("image", installed, seconds=time.monotonic() - variant_started,
                               models=Z_IMAGE, settings=settings)
            if variants > 1:
                try:
                    os.rename(stage_asset.path, destination.path)
                except (FileExistsError, PermissionError) as exc:
                    raise AssetError(f"could not publish variant {destination.name}; destination may have "
                                     f"appeared during generation, refusing to overwrite: {destination.path}") from exc
                target = destination.path / "image.png"
            targets.append(target)
    return targets[0] if variants == 1 else targets


def make_outside_image(asset: Asset, subject: str, *, service: str, kind: str, style: str | None = None,
                       wide: bool = False) -> Path:
    """The same picture request, drawn by an outside service instead of on this PC."""
    if not subject.strip():
        raise AssetError("--subject is empty")
    prompt = compose_prompt(subject, kind=kind, style=style)
    work, started = asset.work("image"), time.monotonic()
    made = outside.draw(service, prompt, work, wide=wide)
    finished, target = work / "image.png", asset.path / "image.png"
    with Image.open(made) as picture:  # these services save PNG, JPEG or WebP under any name
        picture.convert("RGB").save(finished)
        size = list(picture.size)
    asset.finish("image", asset.install({target: finished}), seconds=time.monotonic() - started,
                 models=outside.SERVICES[service][0].licences, settings={
        "subject": subject, "kind": kind, "style": style, "prompt": prompt, "with": service, "size": size})
    return target


def make_sound(machine: Machine, asset: Asset, name: str, prompt: str, *, seconds: float = 3,
               takes: int = 3, seed: int = 1) -> Path:
    """Several takes of one sound, as sounds/<name>_01.wav and so on. Returns their folder."""
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", name):
        raise AssetError("sound names use lowercase letters, digits, - and _")
    if not prompt.strip():
        raise AssetError("--prompt is empty")
    if seconds < 1:
        raise AssetError("the shortest sound Stable Audio makes is 1 second")
    if not 1 <= takes <= 99:
        raise AssetError("--takes must be from 1 to 99")
    wait_for_room("sound")
    work, started = asset.work("sound"), time.monotonic()
    models = {kind: machine.sound_weights / kind for kind in ("checkpoints", "text_encoders")}
    seeds = list(range(seed, seed + takes))
    with ComfyServer(machine.comfy_python, machine.comfy_main, work, models=models) as server:
        made = server.run(graphs.sound_graph(prompt, seconds=seconds, seeds=seeds))
    flacs = [path for path in made if path.suffix.lower() == ".flac"]
    ordered_sources = []
    for take in range(1, takes + 1):
        prefix = f"take{take:02d}_"
        matches = [path for path in flacs if path.name.startswith(prefix)]
        if len(matches) != 1:
            raise AssetError(f"expected one Stable Audio {prefix}*.flac for seed {seeds[take - 1]}, "
                             f"got {[path.name for path in matches]}")
        ordered_sources.append(matches[0])
    if len(flacs) != takes:
        raise AssetError(f"expected {takes} Stable Audio FLAC files, got {[path.name for path in flacs]}")
    folder = asset.path / "sounds"
    ready = {}
    for take, source in enumerate(ordered_sources, start=1):
        wav = work / f"{name}_{take:02d}.wav"
        run_worker([machine.ffmpeg, "-y", "-i", source, "-af", TRIM_END, "-c:a", "pcm_s16le", wav],
                   log=wav.with_suffix(".log"))
        ready[folder / wav.name] = wav
    targets = asset.install(ready)
    for old in set(folder.glob(f"{name}_[0-9][0-9].wav")) - set(targets):
        old.unlink()
    asset.finish(f"sound-{name}", targets, seconds=time.monotonic() - started, models=STABLE_AUDIO,
                 settings={"prompt": prompt, "length_s": seconds, "seeds": seeds})
    return folder


def use_image(asset: Asset, source: Path, *, kind: str, licence: str) -> Path:
    """Start from the user's own picture instead of a generated one."""
    try:
        with Image.open(source) as picture:
            picture.verify()
    except (OSError, SyntaxError) as exc:
        raise AssetError(f"cannot use {source} as a picture: {exc}") from exc
    asset.path.mkdir(parents=True, exist_ok=True)
    target = asset.path / f"image{source.suffix.lower()}"
    same_file = source.resolve() == target.resolve()
    if not same_file:
        try:
            same_file = source.samefile(target)
        except (OSError, FileNotFoundError):
            same_file = False
    if not same_file:
        shutil.copyfile(source, target)
    asset.finish("image", [target], seconds=0, models={f"supplied image {source.name}": licence},
                 settings={"supplied": True, "kind": kind})
    return target


def cut_out(machine: Machine, asset: Asset) -> Path:
    image = asset.file("image")
    wait_for_room("cutout")
    work, started = asset.work("cutout"), time.monotonic()
    target, made = asset.path / "cutout.png", work / "cutout.png"
    settings = cutout_settings(machine, WORKERS, image)
    run_worker([machine.rig_python, WORKERS / "cutout.py", machine.birefnet, image, made],
               log=work / "worker.log")
    if sha256(image) != settings["image_sha256"]:
        raise AssetError("the source picture changed during background removal, run cutout again")
    asset.finish("cutout", asset.install({target: made}), seconds=time.monotonic() - started,
                 models=BIREFNET, settings=settings)
    return target


def _current_cutout(machine: Machine, asset: Asset, image: Path) -> bool:
    if not asset.current("cutout"):
        return False
    entry = asset.record["steps"]["cutout"]
    if not entry["models"] and not entry["settings"]:
        return True  # A supplied cutout has no local model recipe.
    return (entry["models"] == BIREFNET and bool(entry["settings"].get("recipe"))
            and entry["settings"] == cutout_settings(machine, WORKERS, image))


def _trellis(machine: Machine, work: Path) -> ComfyServer:
    return ComfyServer(machine.trellis_python, machine.trellis_main, work,
                       custom_nodes=graphs.TRELLIS_NODES)


def make_mesh(machine: Machine, asset: Asset, *, detail: str = "medium", seed: int = 1,
              server: ComfyServer | None = None,
              close_server: Callable[[], None] | None = None) -> Path:
    """Generate a mesh; close a prestarted server before Blender makes its preview."""
    cutout = asset.file("cutout")
    if server is None:
        if close_server is not None:
            raise AssetError("close_server needs a prestarted TRELLIS server")
        wait_for_room(f"mesh-{detail}")
    elif close_server is None:
        raise AssetError("a prestarted TRELLIS server needs an owning close_server callback")
    started = time.monotonic()
    context = nullcontext(server) if server is not None else _trellis(machine, asset.work("mesh"))
    with context as running:
        work = running.work
        shutil.copyfile(cutout, work / "input" / "cutout.png")
        made = running.run(graphs.mesh_graph(
            "cutout.png", detail=graphs.MESH_DETAIL[detail], seed=seed))
        uv_bake = getattr(running, "uv_bake", None)
        if not isinstance(uv_bake, dict) or not uv_bake:
            raise WorkerError("TRELLIS returned no verified CPU UV bake")
    meshes = [path for path in made if path.suffix.lower() == ".glb"]
    if len(meshes) != 1:
        raise AssetError(f"expected one mesh from TRELLIS, got {[path.name for path in made]}")
    if close_server is not None:
        close_server()
    target, preview = asset.path / "mesh.glb", work / "mesh_preview.png"
    report = _prop_worker(machine, meshes[0], work, height_m=None, preview=preview)
    triangles = report.get("topology", {}).get("triangles")
    if triangles is not None and "triangles" in uv_bake and triangles != uv_bake["triangles"]:
        raise WorkerError(f"TRELLIS CPU UV bake covered {uv_bake['triangles']} triangles "
                          f"but Blender imported {triangles}")
    settings = {"detail": detail, "seed": seed, "uv_bake": uv_bake}
    if "topology" in report:
        settings["topology"] = report["topology"]
    asset.finish("mesh", asset.install({target: meshes[0], asset.path / preview.name: preview}),
                 seconds=time.monotonic() - started, models=TRELLIS, settings=settings)
    return target


def _prop_worker(machine: Machine, mesh: Path, work: Path, *, height_m: float | None,
                 preview: Path) -> dict:
    """Pictures from four sides, and with a height the finished files too. Returns its report."""
    output, job = work / "out", work / "prop.json"
    job.write_text(json.dumps({"mesh": str(mesh), "output_dir": str(output), "height_m": height_m}),
                   encoding="utf-8")
    run_worker([machine.blender, "-b", "--factory-startup", "--python-exit-code", "1",
                "-P", WORKERS / "prop.py", "--", job], log=work / "prop.log")
    contact_sheet([("0, 90, 180, 270 degrees", sorted(output.glob("view_*.png")))], preview)
    return json.loads((output / "report.json").read_text(encoding="utf-8"))


def finish_prop(machine: Machine, asset: Asset, *, height_m: float) -> Path:
    """Real size, standing on the floor, as GLB and FBX."""
    mesh = asset.file("mesh")
    wait_for_room("prop")
    work, started = asset.work("prop"), time.monotonic()
    preview = work / "prop_preview.png"
    report = _prop_worker(machine, mesh, work, height_m=height_m, preview=preview)
    files = asset.install({asset.path / "prop.glb": work / "out" / "prop.glb",
                           asset.path / "prop.fbx": work / "out" / "prop.fbx",
                           asset.path / preview.name: preview})
    asset.finish("prop", files, seconds=time.monotonic() - started, models={},
                 settings={"height_m": height_m, **report})
    return files[0]


def make(machine: Machine, asset: Asset, finish: Callable[[], Path], *, detail: str = "medium",
         seed: int = 1) -> Path:
    """From an approved picture to a finished asset. Steps that are still up to date are kept."""
    image = asset.file("image")
    if not asset.current("mesh", detail=detail, seed=seed):
        wait_for_room(f"mesh-{detail}")
        # TRELLIS takes about as long to start as the cutout takes to make.
        work = asset.work("mesh")
        with ExitStack() as stack:
            server = stack.enter_context(_trellis(machine, work))
            if not _current_cutout(machine, asset, image):
                cut_out(machine, asset)
            make_mesh(machine, asset, detail=detail, seed=seed, server=server,
                      close_server=stack.close)
    return finish()


def available_clip_sets() -> list[str]:
    return sorted(path.stem for path in CLIP_SETS.glob("*.toml"))


def choose_clips(machine: Machine, clip_set: str | None,
                 clips: list[str]) -> tuple[list[dict], dict[str, str]]:
    if clip_set:
        return load_clips(clip_set, clips, machine.clips)
    if clips:
        raise AssetError("--clips needs --clip-set, the file they come from")
    return [], {}


def load_clips(name: str, wanted: list[str], clips_dir: Path) -> tuple[list[dict], dict[str, str]]:
    """Read `clip_sets/<name>.toml`; returns the chosen clips and the set's licence."""
    clip_set = CLIP_SETS / f"{name}.toml"
    if not clip_set.is_file():
        raise AssetError(f"no clip set {name!r}; available: {available_clip_sets()}")
    raw = tomllib.loads(clip_set.read_text(encoding="utf-8"))
    known = {clip["name"]: clip for clip in raw["clips"]}
    missing = [clip for clip in wanted if clip not in known]
    if missing:
        raise AssetError(f"{clip_set.name} has no clips {missing}; it has {sorted(known)}")
    clips = [{**clip, "file": str(clips_dir / clip.get("file", raw.get("file", ""))),
              "source_map": raw["bones"]}
             for clip_name, clip in known.items() if not wanted or clip_name in wanted]
    return clips, {raw["title"]: raw["licence"]}


def rig(machine: Machine, asset: Asset, *, height_m: float = 1.8, fingers: bool = True,
        clip_set: str | None = None, clips: list[str] | None = None,
        skinning: str = "make-it-animatable", seed: int = 0) -> Path:
    """Humanoid skeleton from Make-It-Animatable, skinned by it or by SkinTokens, plus clips."""
    skintokens = skinning == "skintokens"
    if skintokens and not fingers:
        raise AssetError("--skinning skintokens needs a skeleton with fingers; drop --no-fingers")
    mesh = asset.file("mesh")
    chosen, clip_licence = choose_clips(machine, clip_set, clips or [])
    wait_for_room("rig")
    work, started = asset.work("rig"), time.monotonic()
    mia = Prediction(asset, machine, WORKERS, mesh, "mia", fingers=fingers)
    predicted = mia.path
    if not mia.verified():
        pytorch3d = machine.mia_source.parent / "pytorch3d"
        made = work / "rig.npz"
        run_worker([machine.rig_python, WORKERS / "predict_rig.py", machine.mia_source,
                    machine.mia_weights, mesh, made, *([] if fingers else ["--no-fingers"])],
                   log=work / "predict.log", env={"PYTHONPATH": str(pytorch3d)})
        predicted = mia.stage(made)
    keys = {"mia": mia.key}
    models, settings = MIA, {"height_m": height_m, "fingers": fingers, "skinning": skinning,
                             "prediction_keys": keys}
    skinned = predicted
    skin = None
    if skintokens:
        wait_for_room("creature")  # the same model as for creatures
        skin = Prediction(asset, machine, WORKERS, mesh, "skintokens", seed=seed,
                          skeleton_key=mia.key,
                          skeleton_sha256=sha256(predicted))
        keys["skintokens"] = skin.key
        skinned = skin.path
        if not skin.verified():
            made = work / "skinned.npz"
            run_worker([machine.creature_python, WORKERS / "predict_rig_skintokens.py",
                        machine.skintokens_source, machine.skintokens_weights, mesh, made,
                        "--skeleton", predicted, "--seed", str(seed)],
                       log=work / "skinning.log")
            skinned = skin.stage(made)
        models, settings = {**MIA, **SKINTOKENS}, {**settings, "seed": seed}
    output = work / "out"
    job = work / "bind.json"
    job.write_text(json.dumps({"mesh": str(mesh), "rig": str(skinned), "output_dir": str(output),
                               "height_m": height_m, "clips": chosen}, indent=2), encoding="utf-8")
    run_worker([machine.blender, "-b", "--factory-startup", "--python-exit-code", "1",
                "-P", WORKERS / "bind.py", "--", job], log=work / "bind.log")
    mia.publish()
    if skin is not None:
        skin.publish()
    names = [clip["name"] for clip in chosen]
    return _collect_rig(asset, output, names, seconds=time.monotonic() - started,
                        models={**models, **clip_licence},
                        settings={**settings, "clips": names})


def rig_creature(machine: Machine, asset: Asset, *, heading: float = 0, height_m: float = 1.0,
                 seed: int = 1, clips: list[str] | None = None) -> Path:
    """Skeleton and skinning for a creature (at least four legs, or two and wings), and the clips in its clips.py."""
    mesh, clip_file = asset.file("mesh"), asset.path / "clips.py"
    if not clip_file.is_file():
        if clips:
            raise AssetError(f"no {clip_file} to take clips {clips} from")
        clip_file = None
    else:
        try:
            compile(clip_file.read_text(encoding="utf-8"), str(clip_file), "exec")
        except SyntaxError as exc:
            raise AssetError(f"{clip_file} line {exc.lineno}: {exc.msg}") from exc
    wait_for_room("creature")
    work, started = asset.work("rig"), time.monotonic()
    output, job = work / "out", work / "animate.json"
    skeleton = Prediction(asset, machine, WORKERS, mesh, "creature", seed=seed)
    predicted = skeleton.path
    if not skeleton.verified():
        made = work / "rig.npz"
        run_worker([machine.creature_python, WORKERS / "predict_rig_skintokens.py",
                    machine.skintokens_source, machine.skintokens_weights, mesh, made,
                    "--seed", str(seed)], log=work / "predict.log")
        predicted = skeleton.stage(made)
    job.write_text(json.dumps({"mesh": str(mesh), "rig": str(predicted), "heading": heading,
                               "height_m": height_m, "output_dir": str(output),
                               "clip_file": clip_file and str(clip_file), "clips": clips or None},
                              indent=2), encoding="utf-8")
    run_worker([machine.blender, "-b", "--factory-startup", "--python-exit-code", "1",
                "-P", WORKERS / "animate_creature.py", "--", job], log=work / "animate.log")
    skeleton.publish()
    made = json.loads((output / "rig_report.json").read_text(encoding="utf-8"))["clips"]
    return _collect_rig(asset, output, list(made), seconds=time.monotonic() - started,
                        models=SKINTOKENS, settings={"heading": heading, "height_m": height_m,
                                                     "seed": seed, "clips": list(made),
                                                     "prediction_keys": {"creature": skeleton.key}})


def _collect_rig(asset: Asset, output: Path, clips: list[str], *, seconds: float,
                 models: dict[str, str], settings: dict) -> Path:
    previews = output / "previews"
    contact_sheet([("bind", sorted(previews.glob("bind_*.png"))),
                   *((name, sorted(previews.glob(f"{name}_[0-9].png"))) for name in clips)],
                  output / "rig_preview.png")
    files = asset.install({asset.path / name: output / name for name in (
        "character.glb", "character.fbx", "character.blend", "rig_report.json", "rig_preview.png")})
    asset.finish("rig", files, seconds=seconds, models=models, settings=settings)
    return asset.path / "character.glb"


def film(machine: Machine, asset: Asset, *, clips: list[str] | None = None, size: int = 1080) -> Path:
    """Show a rigged character's clips in one MP4, one after another."""
    asset.file("rig")
    if size % 2:
        raise AssetError("--size must be an even number")
    available = json.loads((asset.path / "rig_report.json").read_text(encoding="utf-8"))["clips"]
    chosen = clips or list(available)
    if not chosen:
        raise AssetError(f"{asset.name} was rigged without clips")
    if unknown := set(chosen) - set(available):
        raise AssetError(f"{asset.name} has no clip {sorted(unknown)}; it has {sorted(available)}")
    wait_for_room("video")
    work, started = asset.work("video"), time.monotonic()
    frames = work / "frames"

    def shoot(name: str) -> None:
        job = work / f"film-{name}.json"
        job.write_text(json.dumps({"output_dir": str(frames), "size": size, "fps": FPS, "clips": [
            {"name": name, "loop": available[name]["loop"]}]}), encoding="utf-8")
        run_worker([machine.blender, "-b", "--factory-startup", asset.path / "character.blend", "--python-exit-code", "1",
                    "-P", WORKERS / "film.py", "--", job], log=work / f"film-{name}.log")

    with ThreadPoolExecutor(FILMS_AT_ONCE) as pool:
        list(pool.map(shoot, chosen))
    shots = [shot for name in chosen for shot in sorted((frames / name).glob("*.png"))]
    listing = work / "frames.txt"
    listing.write_text("".join(f"file '{shot.as_posix()}'\n" for shot in shots), encoding="utf-8")
    target, made = asset.path / "animation.mp4", work / "animation.mp4"
    # Number decoded pictures at the animation rate. Concat durations alone round
    # to the PNG demuxer's time base and can duplicate or skip frames.
    run_worker([machine.ffmpeg, "-y", "-f", "concat", "-safe", "0", "-r", str(FPS), "-i", listing,
                "-r", str(FPS), "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", made], log=work / "encode.log")
    shutil.rmtree(frames)
    asset.finish("video", asset.install({target: made}), seconds=time.monotonic() - started, models={},
                 settings={"clips": chosen, "size": size})
    return target
