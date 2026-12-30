"""Choosing the humanoid skinning model; needs no GPU, model or Blender."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from assetwright import cli, pipeline
from assetwright.library import Asset, AssetError


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Call `pipeline.rig` with every model, Blender and the wait replaced by recorders."""
    mia_source, mia_weights = tmp_path / "mia-source", tmp_path / "mia-weights"
    skintokens_source, skintokens_weights = tmp_path / "skintokens-source", tmp_path / "skintokens-weights"
    for folder in (mia_source, mia_weights, skintokens_source, skintokens_weights):
        folder.mkdir()
    (mia_source / "predictor.py").write_bytes(b"MIA source")
    (mia_weights / "model.pth").write_bytes(b"MIA weights")
    (skintokens_source / "predictor.py").write_bytes(b"SkinTokens source")
    (skintokens_weights / "model.ckpt").write_bytes(b"SkinTokens weights")
    machine = SimpleNamespace(
        rig_python=tmp_path / "rig-python.exe",
        mia_source=mia_source,
        mia_weights=mia_weights,
        blender=tmp_path / "blender.exe",
        clips=tmp_path / "clips",
        creature_python=tmp_path / "creature-python.exe",
        skintokens_source=skintokens_source,
        skintokens_weights=skintokens_weights,
    )
    asset = Asset(tmp_path / "library", "guard")
    asset.path.mkdir(parents=True)
    (asset.path / "mesh.glb").write_bytes(b"glb")
    asset.finish("mesh", [asset.path / "mesh.glb"], seconds=0, settings={}, models={})
    seen = SimpleNamespace(commands=[], stages=[], bound=None, record=None, predictions=[])

    def run_worker(command, **_kwargs):
        seen.commands.append([str(part) for part in command])
        if len(command) > 5 and Path(command[1]).name in {"predict_rig.py", "predict_rig_skintokens.py"}:
            output = Path(command[5])
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(b"rig")
            seen.predictions.append(output.read_bytes())
        if "--" in command:
            seen.bound = json.loads(Path(command[-1]).read_text(encoding="utf-8"))["rig"]

    def collect(asset, output, clips, **record):
        seen.record = record
        return output

    monkeypatch.setattr(pipeline, "run_worker", run_worker)
    monkeypatch.setattr(pipeline, "wait_for_room", seen.stages.append)
    monkeypatch.setattr(pipeline, "_collect_rig", collect)

    def call(**options):
        pipeline.rig(machine, asset, **options)
        return seen

    call.seen = seen
    return call


def skintokens_calls(seen):
    return [c for c in seen.commands if any("predict_rig_skintokens" in part for part in c)]


def test_default_skinning_stays_with_make_it_animatable(run):
    seen = run()
    assert not skintokens_calls(seen)
    assert seen.predictions == [b"rig"]
    assert seen.bound.endswith("rig.npz")
    assert seen.stages == ["rig"]
    assert seen.record["models"] == pipeline.MIA
    assert seen.record["settings"]["skinning"] == "make-it-animatable"
    assert "seed" not in seen.record["settings"]


def test_skintokens_skins_the_predicted_skeleton_and_binds_that(run):
    seen = run(skinning="skintokens", seed=7)
    assert seen.stages == ["rig", "creature"]
    assert len(seen.predictions) == 2
    assert seen.predictions == [b"rig", b"rig"]
    (command,) = skintokens_calls(seen)
    skeleton_file = command[command.index("--skeleton") + 1]
    assert skeleton_file.endswith("rig.npz")
    assert command[command.index("--seed") + 1] == "7"
    assert seen.bound != skeleton_file
    assert seen.bound in command
    assert seen.record["models"] == {**pipeline.MIA, **pipeline.SKINTOKENS}
    assert seen.record["settings"]["skinning"] == "skintokens"
    assert seen.record["settings"]["seed"] == 7


def test_skintokens_without_fingers_is_refused_before_any_model_runs(run):
    with pytest.raises(AssetError, match="fingers"):
        run(skinning="skintokens", fingers=False)
    assert not run.seen.commands
    assert not run.seen.stages


def test_the_command_line_defaults_to_make_it_animatable():
    args = cli.build_parser().parse_args(["rig", "guard"])
    assert (args.skinning, args.seed) == ("make-it-animatable", 0)
