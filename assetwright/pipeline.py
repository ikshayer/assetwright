"""The stages: image -> cutout -> mesh -> prop or rig -> video, and sound. Each one reads and writes files in the asset folder."""

from __future__ import annotations

import json
import re
import shutil
import time
import tomllib
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path

from PIL import Image

from assetwright import graphs, outside, tools
from assetwright.comfy import ComfyServer
from assetwright.config import REPO, Machine
from assetwright.library import Asset, AssetError, sha256
from assetwright.process import run_worker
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
               seed: int = 1, width: int = 1024, height: int = 1280) -> Path:
    if not subject.strip():
        raise AssetError("--subject is empty")
    prompt = compose_prompt(subject, kind=kind, style=style)
    wait_for_room("image")
    work, started = asset.work("image"), time.monotonic()
    models = {name: machine.image_weights / name
              for name in ("diffusion_models", "text_encoders", "vae")}
    with ComfyServer(machine.comfy_python, machine.comfy_main, work, models=models) as server:
        made = server.run(graphs.image_graph(prompt, seed=seed, width=width, height=height))
    target = asset.path / "image.png"
    asset.finish("image", asset.install({target: made[0]}), seconds=time.monotonic() - started, models=Z_IMAGE, settings={
        "subject": subject, "kind": kind, "style": style, "prompt": prompt, "seed": seed,
        "size": [width, height]})
    return target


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
    folder = asset.path / "sounds"
    ready = {}
    for take, source in enumerate(made, start=1):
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
    shutil.copyfile(source, target)
    asset.finish("image", [target], seconds=0, models={f"supplied image {source.name}": licence},
                 settings={"supplied": True, "kind": kind})
    return target


def cut_out(machine: Machine, asset: Asset) -> Path:
    image = asset.file("image")
    wait_for_room("cutout")
    work, started = asset.work("cutout"), time.monotonic()
    target, made = asset.path / "cutout.png", work / "cutout.png"
    run_worker([machine.rig_python, WORKERS / "cutout.py", machine.birefnet, image, made],
               log=work / "worker.log")
    asset.finish("cutout", asset.install({target: made}), seconds=time.monotonic() - started, models=BIREFNET, settings={})
    return target


def _trellis(machine: Machine, work: Path) -> ComfyServer:
    return ComfyServer(machine.trellis_python, machine.trellis_main, work,
                       custom_nodes=graphs.TRELLIS_NODES)


def make_mesh(machine: Machine, asset: Asset, *, detail: str = "medium", seed: int = 1,
              server: ComfyServer | None = None) -> Path:
    """`server` is a TRELLIS server that is already starting; without it, one runs for this mesh."""
    cutout = asset.file("cutout")
    wait_for_room(f"mesh-{detail}")
    started = time.monotonic()
    with nullcontext(server) if server else _trellis(machine, asset.work("mesh")) as running:
        work = running.work
        shutil.copyfile(cutout, work / "input" / "cutout.png")
        made = running.run(graphs.mesh_graph(
            "cutout.png", detail=graphs.MESH_DETAIL[detail], seed=seed))
    meshes = [path for path in made if path.suffix == ".glb"]
    if len(meshes) != 1:
        raise AssetError(f"expected one mesh from TRELLIS, got {[p.name for p in made]}")
    target, preview = asset.path / "mesh.glb", work / "mesh_preview.png"
    _prop_worker(machine, meshes[0], work, height_m=None, preview=preview)
    asset.finish("mesh", asset.install({target: meshes[0], asset.path / preview.name: preview}),
                 seconds=time.monotonic() - started, models=TRELLIS,
                 settings={"detail": detail, "seed": seed})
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
    asset.file("image")
    if not asset.current("mesh", detail=detail, seed=seed):
        wait_for_room(f"mesh-{detail}")
        # TRELLIS takes about as long to start as the cutout takes to make.
        with _trellis(machine, asset.work("mesh")) as server:
            if not asset.current("cutout"):
                cut_out(machine, asset)
            make_mesh(machine, asset, detail=detail, seed=seed, server=server)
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
    predicted = work / "rig.npz"
    pytorch3d = machine.mia_source.parent / "pytorch3d"
    run_worker([machine.rig_python, WORKERS / "predict_rig.py", machine.mia_source,
                machine.mia_weights, mesh, predicted, *([] if fingers else ["--no-fingers"])],
               log=work / "predict.log", env={"PYTHONPATH": str(pytorch3d)})
    models, settings = MIA, {"height_m": height_m, "fingers": fingers, "skinning": skinning}
    skinned = predicted
    if skintokens:
        wait_for_room("creature")  # the same model as for creatures
        skinned = work / "skinned.npz"
        run_worker([machine.creature_python, WORKERS / "predict_rig_skintokens.py",
                    machine.skintokens_source, machine.skintokens_weights, mesh, skinned,
                    "--skeleton", predicted, "--seed", str(seed)],
                   log=work / "skinning.log")
        models, settings = {**MIA, **SKINTOKENS}, {**settings, "seed": seed}
    output = work / "out"
    job = work / "bind.json"
    job.write_text(json.dumps({"mesh": str(mesh), "rig": str(skinned), "output_dir": str(output),
                               "height_m": height_m, "clips": chosen}, indent=2), encoding="utf-8")
    run_worker([machine.blender, "-b", "--factory-startup", "--python-exit-code", "1",
                "-P", WORKERS / "bind.py", "--", job], log=work / "bind.log")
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
    # Kept, because predicting takes longer than everything else and a clip edit does not change it.
    predicted = asset.path / "work" / f"skeleton-{sha256(mesh)[:16]}-{seed}.npz"
    if not predicted.is_file():
        run_worker([machine.creature_python, WORKERS / "predict_rig_skintokens.py",
                    machine.skintokens_source, machine.skintokens_weights, mesh, work / "rig.npz",
                    "--seed", str(seed)], log=work / "predict.log")
        asset.install({predicted: work / "rig.npz"})
    job.write_text(json.dumps({"mesh": str(mesh), "rig": str(predicted), "heading": heading,
                               "height_m": height_m, "output_dir": str(output),
                               "clip_file": clip_file and str(clip_file), "clips": clips or None},
                              indent=2), encoding="utf-8")
    run_worker([machine.blender, "-b", "--factory-startup", "--python-exit-code", "1",
                "-P", WORKERS / "animate_creature.py", "--", job], log=work / "animate.log")
    made = json.loads((output / "rig_report.json").read_text(encoding="utf-8"))["clips"]
    return _collect_rig(asset, output, list(made), seconds=time.monotonic() - started,
                        models=SKINTOKENS, settings={"heading": heading, "height_m": height_m,
                                                     "seed": seed, "clips": list(made)})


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
    listing.write_text("".join(f"file '{shot.as_posix()}'\nduration {1 / FPS:.6f}\n"
                               for shot in shots), encoding="utf-8")
    target, made = asset.path / "animation.mp4", work / "animation.mp4"
    run_worker([machine.ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", listing,
                "-r", str(FPS), "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", made], log=work / "encode.log")
    shutil.rmtree(frames)
    asset.finish("video", asset.install({target: made}), seconds=time.monotonic() - started, models={},
                 settings={"clips": chosen, "size": size})
    return target
