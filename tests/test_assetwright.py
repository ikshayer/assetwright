"""Checks that need no GPU, model or Blender."""

import json
import sys
import tomllib

import pytest

from assetwright import graphs, pipeline, skeleton
from assetwright.library import Asset, AssetError
from assetwright.process import WorkerError, run_worker
from assetwright.prompts import KIND_FRAMING, available_styles, compose_prompt
from assetwright.resources import NEEDS, Room, wait_for_room


def test_skeleton_parents_come_first_and_sides_mirror():
    seen = set()
    for name, parent in skeleton.BONES:
        assert parent is None or parent in seen
        seen.add(name)
    assert len(skeleton.NAMES) == len(skeleton.MIA_NAMES) == len(seen)
    for ours, theirs in zip(skeleton.NAMES, skeleton.MIA_NAMES, strict=True):
        assert ours.endswith(".L") == ("Left" in theirs)
        assert ours.endswith(".R") == ("Right" in theirs)


@pytest.mark.parametrize(("a", "b", "expected"), [
    ("shin.L", "shin.R", True),
    ("forearm.L", "shin.L", True),
    ("index.01.L", "middle.01.L", True),
    ("index.01.L", "hand.L", False),
    ("index.01.L", "hand.R", True),
    ("thigh.L", "thigh.R", False),
    ("spine.002", "forearm.L", False),
])
def test_region_conflicts(a, b, expected):
    regions = skeleton.exclusive_region(a), skeleton.exclusive_region(b)
    assert skeleton.regions_conflict(*regions) is expected
    assert skeleton.regions_conflict(*reversed(regions)) is expected


@pytest.mark.parametrize("kind", sorted(KIND_FRAMING))
def test_no_style_unless_asked(kind):
    plain = compose_prompt("a red chair", kind=kind)
    for style in available_styles():
        raw = tomllib.loads((pipeline.REPO / f"assetwright/styles/{style}.toml").read_text("utf-8"))
        assert raw["prompt"] not in plain
        assert compose_prompt("a red chair", kind=kind, style=style).endswith(raw["prompt"] + ".")


def test_unknown_style_is_an_error():
    with pytest.raises(ValueError, match="available"):
        compose_prompt("a chair", kind="prop", style="nope")


def test_mesh_graph_never_loads_the_non_commercial_background_remover():
    for detail in graphs.MESH_DETAIL.values():
        graph = graphs.mesh_graph("cutout.png", detail=detail, seed=1)
        assert graph["crop"]["inputs"]["remove_background"] is False


def test_clip_sets_map_only_known_bones(tmp_path):
    for name in pipeline.available_clip_sets():
        clips, licence = pipeline.load_clips(name, [], tmp_path)
        assert clips and all(licence.values())
        assert set(clips[0]["source_map"]) <= set(skeleton.NAMES)
        assert {"hips", "thigh.L", "shin.L", "foot.L"} <= set(clips[0]["source_map"])
    with pytest.raises(AssetError, match="moonwalk"):
        pipeline.load_clips(pipeline.available_clip_sets()[0], ["moonwalk"], tmp_path)


def test_asset_records_steps_with_hashes(tmp_path):
    asset = Asset(tmp_path, "crate")
    with pytest.raises(AssetError, match="no mesh yet; run mesh first"):
        asset.file("mesh")
    asset.path.mkdir()
    mesh = asset.path / "mesh.glb"
    mesh.write_bytes(b"glb")
    asset.finish("mesh", [mesh], seconds=1.23, settings={"seed": 1}, models={"m": "MIT"})
    assert asset.file("mesh") == mesh
    step = json.loads((asset.path / "asset.json").read_text())["steps"]["mesh"]
    assert len(step["files"]["mesh.glb"]) == 64


@pytest.mark.parametrize("name", ["", "../x", "Crate", "a b", "con/x"])
def test_unsafe_asset_names(tmp_path, name):
    with pytest.raises(AssetError):
        Asset(tmp_path, name)


def test_failed_worker_reports_its_log(tmp_path):
    with pytest.raises(WorkerError, match="the reason"):
        run_worker([sys.executable, "-c", "print('the reason'); raise SystemExit(3)"],
                   log=tmp_path / "w.log")


def test_every_mesh_detail_has_a_memory_figure():
    assert {f"mesh-{detail}" for detail in graphs.MESH_DETAIL} <= set(NEEDS)


def test_waits_until_both_kinds_of_memory_are_free():
    need = NEEDS["mesh-high"]
    readings = iter([Room(need.vram, 1), Room(1, need.memory), Room(1, need.memory), need])
    said, naps = [], []
    wait_for_room("mesh-high", turn=lambda _say: None, measure=lambda: next(readings), sleep=naps.append, say=said.append)
    assert len(naps) == 3
    assert ["system" in text for text in said] == [True, False]  # repeats are not printed again
