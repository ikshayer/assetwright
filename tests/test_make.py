from contextlib import nullcontext

import pytest

from assetwright import cli, pipeline
from assetwright.config import Machine
from assetwright.library import Asset, AssetError


@pytest.fixture
def ran(tmp_path, monkeypatch):
    """Every stage replaced by one that only records itself. Returns their order."""
    machine = Machine(**dict.fromkeys(Machine.__dataclass_fields__, tmp_path))
    order = []

    def stage(name, step):
        def run(_machine, asset, **options):
            order.append(name)
            path = asset.path / f"{step}.bin"
            path.write_text(name, encoding="utf-8")
            asset.finish(step, [path], seconds=0, models={},
                         settings={key: options[key] for key in ("detail", "seed") if key in options})
            return path
        return run

    monkeypatch.setattr(cli, "load_machine", lambda _needs: machine)
    monkeypatch.setattr(pipeline, "wait_for_room", lambda _stage: None)
    monkeypatch.setattr(pipeline, "_trellis", lambda _machine, _work: nullcontext("server"))
    for name, step in (("cut_out", "cutout"), ("make_mesh", "mesh"), ("finish_prop", "prop"),
                       ("rig", "rig"), ("rig_creature", "rig")):
        monkeypatch.setattr(pipeline, name, stage(name, step))
    return order


def picture(folder, kind):
    asset = Asset(folder, "thing")
    asset.path.mkdir(exist_ok=True)
    (asset.path / "image.png").write_bytes(b"x")
    asset.finish("image", [asset.path / "image.png"], seconds=0, settings={"kind": kind}, models={})


def make(*options):
    return cli.run(cli.build_parser().parse_args(["make", "thing", "--height", "1", *options]))


@pytest.mark.parametrize(("kind", "last"), [
    ("prop", "finish_prop"), ("character", "rig"), ("creature", "rig_creature")])
def test_the_picture_decides_how_it_is_finished(ran, tmp_path, kind, last):
    picture(tmp_path, kind)
    assert "look at" in make()
    assert ran == ["cut_out", "make_mesh", last]


def test_only_what_changed_is_made_again(ran, tmp_path):
    picture(tmp_path, "prop")
    make()
    ran.clear()
    make()
    assert ran == ["finish_prop"]
    ran.clear()
    make("--seed", "2")
    assert ran == ["make_mesh", "finish_prop"]
    ran.clear()
    picture(tmp_path, "prop")
    make("--seed", "2")
    assert ran == ["cut_out", "make_mesh", "finish_prop"]


def test_mistakes_are_caught_before_the_slow_steps(ran, tmp_path):
    with pytest.raises(AssetError, match="no image yet; run image first"):
        make()
    picture(tmp_path, "character")
    with pytest.raises(AssetError, match="wlak"):
        make("--clip-set", "universal-animation-library", "--clips", "wlak")
    with pytest.raises(AssetError, match="--clip-set"):
        make("--clips", "walk")
    assert not ran
