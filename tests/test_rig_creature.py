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

    def run(command, *, log):
        if "--any-shape" in command:
            ran.append("skeleton")
            command[command.index("--any-shape") - 1].write_bytes(b"rig")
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


MACHINE = SimpleNamespace(creature_python="python", skintokens_source="s", skintokens_weights="w",
                          blender="blender")


def test_the_skeleton_is_predicted_again_only_for_another_mesh_or_seed(workers, hound):
    pipeline.rig_creature(MACHINE, hound)
    assert workers[-1]["clip_file"] is None
    (hound.path / "clips.py").write_text("CLIPS = {}", encoding="utf-8")
    pipeline.rig_creature(MACHINE, hound)
    assert workers[-1]["clip_file"].endswith("clips.py")
    assert hound.record["steps"]["rig"]["settings"]["clips"] == ["walk"]
    assert workers.count("skeleton") == 1
    pipeline.rig_creature(MACHINE, hound, seed=2)
    assert workers.count("skeleton") == 2
    (hound.path / "mesh.glb").write_bytes(b"another mesh")
    pipeline.rig_creature(MACHINE, hound, seed=2)
    assert workers.count("skeleton") == 3


def test_mistakes_in_the_clip_file_are_caught_before_anything_runs(workers, hound):
    with pytest.raises(AssetError, match="no .*clips.py"):
        pipeline.rig_creature(MACHINE, hound, clips=["walk"])
    (hound.path / "clips.py").write_text("def walk(:", encoding="utf-8")
    with pytest.raises(AssetError, match="line 1"):
        pipeline.rig_creature(MACHINE, hound)
    assert not workers
