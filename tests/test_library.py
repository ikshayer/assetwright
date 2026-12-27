import pytest

from assetwright.library import Asset, AssetError


def finish(asset, step, **settings):
    path = asset.path / f"{step}.bin"
    asset.path.mkdir(exist_ok=True)
    path.write_text(step, encoding="utf-8")
    asset.finish(step, [path], seconds=0, settings=settings, models={})


def test_rerunning_a_step_makes_the_later_ones_out_of_date(tmp_path):
    asset = Asset(tmp_path, "guard")
    for step in ("image", "cutout", "mesh", "sound-growl"):
        finish(asset, step)
    finish(asset, "image")
    with pytest.raises(AssetError, match="run cutout again"):
        asset.file("cutout")
    asset.file("sound-growl")
    finish(asset, "cutout")
    asset.file("cutout")
    with pytest.raises(AssetError, match="run mesh again"):
        asset.file("mesh")


def test_an_out_of_date_creature_names_the_creature_command(tmp_path):
    asset = Asset(tmp_path, "hound")
    finish(asset, "image", kind="creature")
    with pytest.raises(AssetError, match="no rig yet; run creature first"):
        asset.file("rig")
    finish(asset, "rig")
    finish(asset, "mesh")
    with pytest.raises(AssetError, match="run creature again"):
        asset.file("rig")


def test_nothing_is_replaced_when_one_file_is_in_use(tmp_path, monkeypatch):
    asset = Asset(tmp_path, "guard")
    old, new = [asset.path / n for n in ("a.glb", "b.fbx")], [asset.path / n for n in ("x", "y")]
    asset.path.mkdir()
    for path in (*old, *new):
        path.write_text(path.name, encoding="utf-8")
    old[1].chmod(0o444)  # as unwritable as a file another program holds open
    with pytest.raises(AssetError, match="open in another program"):
        asset.install(dict(zip(old, new, strict=True)))
    assert [path.read_text() for path in old] == ["a.glb", "b.fbx"]
    old[1].chmod(0o666)
    asset.install(dict(zip(old, new, strict=True)))
    assert [path.read_text() for path in old] == ["x", "y"]


def test_a_step_is_current_only_with_the_same_settings_and_files(tmp_path):
    asset = Asset(tmp_path, "guard")
    assert not asset.current("mesh")
    finish(asset, "mesh")
    assert asset.current("mesh")
    assert not asset.current("mesh", seed=2)
    finish(asset, "prop")
    assert asset.current("mesh")  # a prop is made from the mesh, not the other way round
    (asset.path / "mesh.bin").unlink()
    assert not asset.current("mesh")
