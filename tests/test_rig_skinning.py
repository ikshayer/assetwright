"""Choosing the humanoid skinning model; needs no GPU, model or Blender."""

import json
from types import SimpleNamespace

import pytest

from assetwright import cli, pipeline
from assetwright.library import Asset, AssetError


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Call `pipeline.rig` with every model, Blender and the wait replaced by recorders."""
    machine = SimpleNamespace(**{name: tmp_path / name for name in (
        "rig_python", "mia_source", "mia_weights", "blender", "clips", "creature_python",
        "skintokens_source", "skintokens_weights")})
    asset = Asset(tmp_path / "library", "guard")
    asset.path.mkdir(parents=True)
    (asset.path / "mesh.glb").write_bytes(b"glb")
    asset.finish("mesh", [asset.path / "mesh.glb"], seconds=0, settings={}, models={})
    seen = SimpleNamespace(commands=[], stages=[], bound=None, record=None)

    def run_worker(command, **_):
        seen.commands.append([str(part) for part in command])
        if "--" in command:
            seen.bound = json.loads(command[-1].read_text(encoding="utf-8"))["rig"]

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
    assert seen.bound.endswith("rig.npz")
    assert seen.stages == ["rig"]
    assert seen.record["models"] == pipeline.MIA
    assert seen.record["settings"]["skinning"] == "make-it-animatable"
    assert "seed" not in seen.record["settings"]


def test_skintokens_skins_the_predicted_skeleton_and_binds_that(run):
    seen = run(skinning="skintokens", seed=7)
    assert seen.stages == ["rig", "creature"]
    (command,) = skintokens_calls(seen)
    skeleton_file = command[command.index("--skeleton") + 1]
    assert skeleton_file.endswith("rig.npz")
    assert "--smooth" in command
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
