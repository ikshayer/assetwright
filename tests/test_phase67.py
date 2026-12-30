"""Phase 6/7 public cache and timeline contracts; all model workers are faked."""

from __future__ import annotations

import hashlib
import json
import re
import runpy
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pytest
from PIL import Image

from assetwright import pipeline
from assetwright.library import Asset
from assetwright.process import WorkerError


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def put(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def make_asset(tmp_path: Path, name: str = "guard", mesh: bytes = b"mesh-v1") -> Asset:
    asset = Asset(tmp_path / "library", name)
    asset.path.mkdir(parents=True, exist_ok=True)
    mesh_path = put(asset.path / "mesh.glb", mesh)
    asset.finish("mesh", [mesh_path], seconds=0, settings={}, models={})
    return asset


def write_prediction(path: Path, marker: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        np.savez(stream, marker=np.asarray([marker]))


def nested_strings(value):
    if isinstance(value, dict):
        for key, child in value.items():
            yield str(key)
            yield from nested_strings(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from nested_strings(child)
    elif isinstance(value, (str, int, float, bool)):
        yield str(value)


def prediction_cache(asset: Asset, kind: str) -> list[tuple[Path, Path, dict]]:
    folder = asset.path / "work" / "predictions"
    npzs = sorted(folder.glob(f"{kind}-*.npz"))
    pairs = []
    for npz in npzs:
        assert re.fullmatch(rf"{re.escape(kind)}-[0-9a-f]{{64}}\.npz", npz.name)
        manifest_path = npz.with_suffix(".json")
        assert manifest_path.is_file()
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        pairs.append((npz, manifest_path, manifest))
    return pairs


def cache_paths(asset: Asset, kind: str) -> set[Path]:
    return {npz for npz, _manifest_path, _manifest in prediction_cache(asset, kind)}


def one_new_cache(asset: Asset, kind: str, before: set[Path]) -> Path:
    added = cache_paths(asset, kind) - before
    assert len(added) == 1
    return next(iter(added))


def assert_manifest_inputs(npz: Path, manifest: dict, *hashes: str) -> None:
    values = set(nested_strings(manifest))
    assert digest(npz.read_bytes()) in values
    for value in hashes:
        assert value in values


@pytest.fixture
def rig_case(tmp_path, monkeypatch):
    workers = tmp_path / "workers"
    put(workers / "predict_rig.py", b"mia-worker-v1")
    put(workers / "predict_rig_skintokens.py", b"skin-worker-v1")
    put(workers / "bind.py", b"bind-worker")
    mia_source = tmp_path / "mia-source"
    put(mia_source / "predictor.py", b"mia source v1")
    mia_weights = tmp_path / "mia-weights"
    mia_weight_file = put(mia_weights / "model.pth", b"mia weights v1")
    skintokens_source = tmp_path / "skintokens-source"
    put(skintokens_source / "predictor.py", b"skin source v1")
    skintokens_weights = tmp_path / "skintokens-weights"
    skintokens_weight_file = put(skintokens_weights / "model.ckpt", b"skin weights v1")
    clips = tmp_path / "clip-sets"
    clips.mkdir()

    machine = SimpleNamespace(
        rig_python=Path("rig-python"),
        mia_source=mia_source,
        mia_weights=mia_weights,
        blender=Path("blender"),
        clips=clips,
        creature_python=Path("creature-python"),
        skintokens_source=skintokens_source,
        skintokens_weights=skintokens_weights,
    )
    asset = make_asset(tmp_path)
    seen = SimpleNamespace(predictions=[], binds=[], fail_bind=False)

    def run_worker(command, *, log, **_kwargs):
        args = [str(part) for part in command]
        worker = Path(args[1]).name if len(args) > 1 else ""
        if worker in {"predict_rig.py", "predict_rig_skintokens.py"}:
            if worker == "predict_rig.py":
                role = "mia"
            elif "--skeleton" in args:
                role = "skintokens"
            else:
                role = "creature"
            output = Path(args[5])
            if not output.is_absolute():
                output = asset.path / output
            seen.predictions.append((role, output))
            write_prediction(output, f"{role}-{len(seen.predictions)}")
            return
        job_path = Path(args[-1]) if args else None
        if job_path and job_path.suffix == ".json" and job_path.is_file():
            try:
                job = json.loads(job_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                job = {}
            bound = job.get("rig") if isinstance(job, dict) else None
            if isinstance(bound, str):
                seen.binds.append(Path(bound))
            if seen.fail_bind and isinstance(job, dict) and isinstance(bound, str):
                raise WorkerError("fake bind failure")

    def collect(_asset, output, _clips, **_record):
        return output

    monkeypatch.setattr(pipeline, "WORKERS", workers)
    monkeypatch.setattr(pipeline, "run_worker", run_worker)
    monkeypatch.setattr(pipeline, "wait_for_room", lambda _stage: None)
    monkeypatch.setattr(pipeline, "_collect_rig", collect)
    monkeypatch.setattr(pipeline, "contact_sheet", lambda _rows, target: put(target, b"sheet"))
    monkeypatch.setattr(pipeline, "available_clip_sets", lambda: ["fixture"])
    monkeypatch.setattr(
        pipeline,
        "load_clips",
        lambda _set, names, _folder: ([{"name": name} for name in names], {"fixture": "CC0"}),
    )

    def rig(**options):
        return pipeline.rig(machine, asset, **options)

    return SimpleNamespace(
        machine=machine,
        asset=asset,
        seen=seen,
        rig=rig,
        workers=workers,
        mia_weight_file=mia_weight_file,
        skintokens_weight_file=skintokens_weight_file,
    )


def _role_count(case, role: str) -> int:
    return sum(recorded_role == role for recorded_role, _path in case.seen.predictions)


def test_mia_prediction_is_reused_across_clip_and_height_changes(rig_case):
    case = rig_case
    case.rig(height_m=1.0, clip_set="fixture", clips=["walk"])
    first_cache = prediction_cache(case.asset, "mia")
    assert len(first_cache) == 1
    first_path, _manifest_path, manifest = first_cache[0]
    assert_manifest_inputs(
        first_path,
        manifest,
        digest((case.asset.path / "mesh.glb").read_bytes()),
        digest(case.mia_weight_file.read_bytes()),
        digest((case.workers / "predict_rig.py").read_bytes()),
    )

    case.rig(height_m=2.3, clip_set="fixture", clips=["run"])

    assert _role_count(case, "mia") == 1
    assert len(prediction_cache(case.asset, "mia")) == 1
    assert len(case.seen.binds) == 2
    assert case.seen.binds[0] != first_path
    assert case.seen.binds[1] == first_path


def test_mia_cache_key_tracks_mesh_weights_worker_and_fingers(rig_case):
    case = rig_case
    case.rig(fingers=True)
    paths = [next(iter(cache_paths(case.asset, "mia")))]

    before = cache_paths(case.asset, "mia")
    put(case.asset.path / "mesh.glb", b"exact-mesh-change")
    case.rig(fingers=True)
    paths.append(one_new_cache(case.asset, "mia", before))

    before = cache_paths(case.asset, "mia")
    put(case.mia_weight_file, b"mia weights content changed")
    case.rig(fingers=True)
    paths.append(one_new_cache(case.asset, "mia", before))

    before = cache_paths(case.asset, "mia")
    put(case.workers / "predict_rig.py", b"mia-worker-v2")
    case.rig(fingers=True)
    paths.append(one_new_cache(case.asset, "mia", before))

    before = cache_paths(case.asset, "mia")
    case.rig(fingers=False)
    paths.append(one_new_cache(case.asset, "mia", before))
    assert len(set(paths)) == 5
    assert _role_count(case, "mia") == 5


def test_corrupt_or_unverified_prediction_cache_is_recomputed(rig_case):
    case = rig_case
    case.rig()
    npz, manifest_path, _manifest = prediction_cache(case.asset, "mia")[0]
    assert _role_count(case, "mia") == 1

    put(npz, b"truncated NPZ")
    case.rig()
    assert _role_count(case, "mia") == 2
    npz, manifest_path, manifest = prediction_cache(case.asset, "mia")[0]
    assert_manifest_inputs(npz, manifest)
    with np.load(npz) as checked:
        assert "marker" in checked.files

    manifest_path.unlink()
    case.rig()
    assert _role_count(case, "mia") == 3
    npz, manifest_path, manifest = prediction_cache(case.asset, "mia")[0]
    assert manifest_path.is_file()
    assert_manifest_inputs(npz, manifest)


def test_failed_bind_does_not_publish_an_unconsumed_prediction(rig_case):
    case = rig_case
    case.seen.fail_bind = True
    with pytest.raises(WorkerError, match="fake bind failure"):
        case.rig()
    assert not prediction_cache(case.asset, "mia")


def test_skintokens_cache_tracks_seed_skeleton_weights_and_rebinds(rig_case):
    case = rig_case
    case.rig(skinning="skintokens", seed=7, height_m=1.0,
             clip_set="fixture", clips=["walk"])
    mia_path = prediction_cache(case.asset, "mia")[0][0]
    skin_path, _skin_manifest_path, skin_manifest = prediction_cache(case.asset, "skintokens")[0]
    assert_manifest_inputs(
        skin_path,
        skin_manifest,
        digest(case.skintokens_weight_file.read_bytes()),
        digest((case.workers / "predict_rig_skintokens.py").read_bytes()),
        digest(mia_path.read_bytes()),
    )

    case.rig(skinning="skintokens", seed=7, height_m=2.0,
             clip_set="fixture", clips=["run"])
    assert _role_count(case, "mia") == 1
    assert _role_count(case, "skintokens") == 1
    assert case.seen.binds[-2] != skin_path
    assert case.seen.binds[-1] == skin_path

    before = cache_paths(case.asset, "skintokens")
    case.rig(skinning="skintokens", seed=8)
    assert _role_count(case, "mia") == 1
    assert _role_count(case, "skintokens") == 2
    seed_path = one_new_cache(case.asset, "skintokens", before)
    assert seed_path != skin_path

    put(case.mia_weight_file, b"new MIA skeleton source")
    case.rig(skinning="skintokens", seed=8)
    assert _role_count(case, "mia") == 2
    assert _role_count(case, "skintokens") == 3

    put(case.skintokens_weight_file, b"new SkinTokens weights")
    case.rig(skinning="skintokens", seed=8)
    assert _role_count(case, "skintokens") == 4

    put(case.workers / "predict_rig_skintokens.py", b"skin-worker-v2")
    case.rig(skinning="skintokens", seed=8)
    assert _role_count(case, "skintokens") == 5


def test_creature_skeleton_prediction_is_reused_across_height_and_clip_changes(
    tmp_path, monkeypatch
):
    workers = tmp_path / "workers"
    put(workers / "predict_rig_skintokens.py", b"creature-worker-v1")
    source = tmp_path / "skintokens-source"
    put(source / "predictor.py", b"creature source v1")
    weights = tmp_path / "skintokens-weights"
    weight = put(weights / "model.ckpt", b"creature weights v1")
    asset = make_asset(tmp_path, "beast")
    machine = SimpleNamespace(
        creature_python=Path("creature-python"),
        skintokens_source=source,
        skintokens_weights=weights,
        blender=Path("blender"),
    )
    predictions = []

    def run_worker(command, *, log, **_kwargs):
        args = [str(part) for part in command]
        worker = Path(args[1]).name if len(args) > 1 else ""
        if worker == "predict_rig_skintokens.py":
            output = Path(args[5])
            if not output.is_absolute():
                output = asset.path / output
            predictions.append(output)
            write_prediction(output, f"creature-{len(predictions)}")
            return
        job_path = Path(args[-1]) if args else None
        if job_path and job_path.suffix == ".json" and job_path.is_file():
            job = json.loads(job_path.read_text(encoding="utf-8"))
            output = Path(job["output_dir"])
            output.mkdir(parents=True, exist_ok=True)
            for filename in ("character.glb", "character.fbx", "character.blend"):
                put(output / filename, b"rigged")
            clips = {"walk": {}} if job.get("clip_file") else {}
            put(output / "rig_report.json", json.dumps({"clips": clips}).encode())

    monkeypatch.setattr(pipeline, "WORKERS", workers)
    monkeypatch.setattr(pipeline, "run_worker", run_worker)
    monkeypatch.setattr(pipeline, "wait_for_room", lambda _stage: None)
    monkeypatch.setattr(pipeline, "contact_sheet", lambda _rows, target: put(target, b"sheet"))

    pipeline.rig_creature(machine, asset, height_m=1.0, seed=5)
    first = prediction_cache(asset, "creature")
    assert len(first) == 1
    path = first[0][0]
    manifest = first[0][2]
    assert_manifest_inputs(
        path,
        manifest,
        digest((asset.path / "mesh.glb").read_bytes()),
        digest(weight.read_bytes()),
        digest((workers / "predict_rig_skintokens.py").read_bytes()),
    )

    put(asset.path / "clips.py", b"CLIPS = {}\n")
    pipeline.rig_creature(machine, asset, height_m=2.0, seed=5, clips=["walk"])
    assert len(predictions) == 1
    assert len(prediction_cache(asset, "creature")) == 1

    pipeline.rig_creature(machine, asset, height_m=2.0, seed=6, clips=["walk"])
    assert len(predictions) == 2
    put(asset.path / "mesh.glb", b"creature mesh changed")
    pipeline.rig_creature(machine, asset, height_m=2.0, seed=6, clips=["walk"])
    assert len(predictions) == 3
    put(weight, b"creature weights changed")
    pipeline.rig_creature(machine, asset, height_m=2.0, seed=6, clips=["walk"])
    assert len(predictions) == 4


class CutoutAndMeshServer:
    instances: ClassVar[list] = []

    def __init__(self, _python, _main, work, **_kwargs):
        self.work = Path(work)
        self.work.mkdir(parents=True, exist_ok=True)
        (self.work / "input").mkdir(parents=True, exist_ok=True)
        (self.work / "output").mkdir(parents=True, exist_ok=True)
        self.closed = False
        self.__class__.instances.append(self)

    def __enter__(self):
        self.work.mkdir(parents=True, exist_ok=True)
        return self

    def __exit__(self, *_exc):
        self.closed = True

    def run(self, _graph):
        self.uv_bake = {"implementation": "mock"}
        output = self.work / "output" / "mesh.glb"
        put(output, b"fake mesh")
        return [output]


def _make_machine(tmp_path):
    birefnet = tmp_path / "birefnet"
    put(birefnet / "model.pth", b"BiRefNet weights v1")
    return SimpleNamespace(
        rig_python=Path("rig-python"),
        comfy_python=Path("comfy-python"),
        comfy_main=Path("ComfyUI/main.py"),
        birefnet=birefnet,
        trellis_python=Path("trellis-python"),
        trellis_main=Path("Trellis/main.py"),
        blender=Path("blender"),
    )


def _make_source(tmp_path, name="prop"):
    asset = Asset(tmp_path / "library", name)
    asset.path.mkdir(parents=True, exist_ok=True)
    image = asset.path / "image.png"
    Image.new("RGB", (8, 8), (20, 40, 60)).save(image)
    asset.finish("image", [image], seconds=0, settings={"kind": "prop"}, models={})
    return asset, image


def _fake_make(monkeypatch, asset):
    CutoutAndMeshServer.instances = []
    cutout_calls = []
    monkeypatch.setattr(pipeline, "ComfyServer", CutoutAndMeshServer)
    monkeypatch.setattr(pipeline, "wait_for_room", lambda _stage: None)

    def run_worker(command, *, log, **_kwargs):
        args = [str(part) for part in command]
        if len(args) > 1 and Path(args[1]).name == "cutout.py":
            output = Path(args[4])
            if not output.is_absolute():
                output = asset.path / output
            output.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGBA", (8, 8), (180, 80, 30, 255)).save(output)
            cutout_calls.append(output)

    monkeypatch.setattr(pipeline, "run_worker", run_worker)

    def prop_worker(_machine, _mesh, _work, *, height_m, preview):
        put(preview, b"preview")
        return {}

    monkeypatch.setattr(pipeline, "_prop_worker", prop_worker)
    return cutout_calls


def test_generated_birefnet_cutout_records_exact_image_and_recipe_and_is_reused(
    tmp_path, monkeypatch
):
    machine = _make_machine(tmp_path)
    asset, image = _make_source(tmp_path)
    cutout_calls = _fake_make(monkeypatch, asset)

    def finish():
        return asset.path / "mesh.glb"

    pipeline.make(machine, asset, finish, detail="medium", seed=1)
    first = asset.record["steps"]["cutout"]
    assert first["settings"]["image_sha256"] == digest(image.read_bytes())
    assert first["settings"]["recipe"]
    assert any("birefnet" in key.lower() for key in first["models"])
    assert len(cutout_calls) == 1

    pipeline.make(machine, asset, finish, detail="medium", seed=2)
    assert len(cutout_calls) == 1

    put(machine.birefnet / "model.pth", b"BiRefNet weights v2")
    pipeline.make(machine, asset, finish, detail="medium", seed=3)
    assert len(cutout_calls) == 2
    updated = asset.record["steps"]["cutout"]
    assert updated["settings"]["image_sha256"] == digest(image.read_bytes())
    assert updated["settings"]["recipe"] != first["settings"]["recipe"]
    assert all(server.closed for server in CutoutAndMeshServer.instances)


@pytest.mark.parametrize("generated", [False, True], ids=["manual-cutout", "legacy-generated-cutout"])
def test_legacy_generated_cutout_misses_but_manual_model_free_cutout_remains_usable(
    tmp_path, monkeypatch, generated
):
    machine = _make_machine(tmp_path)
    asset, _image = _make_source(tmp_path, "legacy" if generated else "manual")
    cutout = put(asset.path / "cutout.png", b"manual-alpha")
    asset.finish(
        "cutout",
        [cutout],
        seconds=0,
        settings={},
        models={"BiRefNet": "recorded model"} if generated else {},
    )
    cutout_calls = _fake_make(monkeypatch, asset)

    pipeline.make(machine, asset, lambda: asset.path / "mesh.glb", detail="medium", seed=2)

    assert bool(cutout_calls) is generated
    assert all(server.closed for server in CutoutAndMeshServer.instances)


def _film_worker_schedule(monkeypatch):
    class StubModule(types.ModuleType):
        def __getattr__(self, _name):
            return object

    bpy = StubModule("bpy")
    bpy.types = SimpleNamespace(Object=object)
    mathutils = StubModule("mathutils")
    for name in ("Vector", "Matrix", "Quaternion", "Euler"):
        setattr(mathutils, name, object)
    monkeypatch.setitem(sys.modules, "bpy", bpy)
    monkeypatch.setitem(sys.modules, "mathutils", mathutils)
    worker = Path(__file__).resolve().parents[1] / "assetwright" / "workers" / "film.py"
    return runpy.run_path(str(worker))["schedule"]


def test_film_schedule_holds_the_final_pose_without_rescheduling_its_render(monkeypatch):
    schedule = _film_worker_schedule(monkeypatch)
    entries = schedule(10, loop=False, fps=30)

    assert len(entries) == 69
    yaws = list(dict.fromkeys(yaw for _frame, yaw in entries))
    assert len(yaws) == 3
    for yaw in yaws:
        frames = [frame for frame, scheduled_yaw in entries if scheduled_yaw == yaw]
        assert frames == [*range(11), *([10] * 12)]
        assert len(set(frames)) == 11


def test_film_uses_input_and_output_rate_and_one_timeline_entry_per_frame(
    tmp_path, monkeypatch
):
    asset = Asset(tmp_path / "library", "clip")
    asset.path.mkdir(parents=True, exist_ok=True)
    blend = put(asset.path / "character.blend", b"blend")
    report = put(
        asset.path / "rig_report.json",
        json.dumps({"clips": {"hit_chest": {"loop": False}}}).encode(),
    )
    for name, data in (("character.glb", b"glb"), ("character.fbx", b"fbx")):
        put(asset.path / name, data)
    asset.finish(
        "rig",
        [asset.path / "character.glb", asset.path / "character.fbx", blend, report],
        seconds=0,
        settings={"clips": ["hit_chest"]},
        models={},
    )
    machine = SimpleNamespace(blender=Path("blender"), ffmpeg=Path("ffmpeg"), clips=tmp_path / "clips")
    calls = []
    encoder = {}

    def run_worker(command, *, log, **_kwargs):
        args = [str(part) for part in command]
        calls.append(args)
        job_path = Path(args[-1])
        if job_path.suffix == ".json" and job_path.is_file():
            job = json.loads(job_path.read_text(encoding="utf-8"))
            output = Path(job["output_dir"]) / "hit_chest"
            output.mkdir(parents=True, exist_ok=True)
            for index in range(69):
                Image.new("RGB", (8, 8), (index % 255, 0, 0)).save(output / f"{index:05d}.png")
            return
        if any(Path(arg).name.lower().startswith("ffmpeg") for arg in args):
            encoder["args"] = args
            timeline_path = next(Path(arg) for arg in args if arg.lower().endswith("frames.txt"))
            encoder["entries"] = [
                line for line in timeline_path.read_text(encoding="utf-8").splitlines()
                if line.startswith("file ")
            ]
            put(Path(args[-1]), b"fake mp4")

    monkeypatch.setattr(pipeline, "run_worker", run_worker)
    monkeypatch.setattr(pipeline, "wait_for_room", lambda _stage: None)

    result = pipeline.film(machine, asset, clips=["hit_chest"], size=240)

    assert result.is_file()
    args = encoder["args"]
    input_index = args.index("-i")
    rate_indices = [
        index for index, value in enumerate(args[:-1])
        if value == "-r" and args[index + 1] == "30"
    ]
    assert any(index < input_index for index in rate_indices)
    assert any(index > input_index for index in rate_indices)
    assert len(encoder["entries"]) == 69
    assert len(calls) >= 2
