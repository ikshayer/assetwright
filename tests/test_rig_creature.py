import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from assetwright import pipeline
from assetwright.library import Asset, AssetError


@pytest.fixture
def workers(tmp_path, monkeypatch):
    """Stands in for SkinTokens and Blender; returns what was run and each Blender job."""
    ran = []

    def run(command, *, log, **_kwargs):
        args = [str(part) for part in command]
        if len(args) > 5 and Path(args[1]).name == "predict_rig_skintokens.py":
            ran.append("skeleton")
            output = Path(args[5])
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(b"rig")
            return
        job = json.loads(Path(command[-1]).read_text(encoding="utf-8"))
        ran.append(job)
        out = Path(job["output_dir"])
        out.mkdir()
        for name in ("character.glb", "character.fbx", "character.blend"):
            (out / name).write_bytes(b"x")
        clips = {"walk": {}} if job["clip_file"] else {}
        (out / "rig_report.json").write_text(json.dumps({"clips": clips}), encoding="utf-8")

    monkeypatch.setattr(pipeline, "run_worker", run)
    monkeypatch.setattr(pipeline, "wait_for_room", lambda _stage: None)
    monkeypatch.setattr(pipeline, "contact_sheet", lambda _rows, target: target.write_bytes(b"x"))
    return ran


@pytest.fixture
def hound(tmp_path):
    asset = Asset(tmp_path, "hound")
    asset.path.mkdir()
    (asset.path / "mesh.glb").write_bytes(b"mesh")
    asset.finish("mesh", [asset.path / "mesh.glb"], seconds=0, settings={}, models={})
    return asset


@pytest.fixture
def machine(tmp_path):
    source, weights = tmp_path / "skintokens-source", tmp_path / "skintokens-weights"
    source.mkdir()
    weights.mkdir()
    (source / "predictor.py").write_bytes(b"SkinTokens source")
    (weights / "model.ckpt").write_bytes(b"SkinTokens weights")
    python = tmp_path / "creature-python.exe"
    python.write_bytes(b"python fixture")
    return SimpleNamespace(
        creature_python=python,
        skintokens_source=source,
        skintokens_weights=weights,
        blender=tmp_path / "blender.exe",
    )


def test_the_skeleton_is_predicted_again_only_for_another_mesh_or_seed(workers, hound, machine):
    pipeline.rig_creature(machine, hound)
    assert workers[-1]["clip_file"] is None
    (hound.path / "clips.py").write_text("CLIPS = {}", encoding="utf-8")
    pipeline.rig_creature(machine, hound)
    assert workers[-1]["clip_file"].endswith("clips.py")
    assert hound.record["steps"]["rig"]["settings"]["clips"] == ["walk"]
    assert workers.count("skeleton") == 1
    pipeline.rig_creature(machine, hound, seed=2)
    assert workers.count("skeleton") == 2
    (hound.path / "mesh.glb").write_bytes(b"another mesh")
    pipeline.rig_creature(machine, hound, seed=2)
    assert workers.count("skeleton") == 3


def test_mistakes_in_the_clip_file_are_caught_before_anything_runs(workers, hound, machine):
    with pytest.raises(AssetError, match="no .*clips.py"):
        pipeline.rig_creature(machine, hound, clips=["walk"])
    (hound.path / "clips.py").write_text("def walk(:", encoding="utf-8")
    with pytest.raises(AssetError, match="line 1"):
        pipeline.rig_creature(machine, hound)
    assert not workers
