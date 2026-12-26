"""Pictures from outside services, with the service's program replaced by a small script."""
import sys

import pytest

from assetwright import cli, outside
from assetwright.library import Asset, AssetError
from assetwright.process import WorkerError
from tests.test_tools import status, write_machine

DRAWS = "from PIL import Image; import sys; open('asked.txt', 'w').write(sys.stdin.read()); Image.new('RGB', (1024, 1280)).save('picture.png')"


@pytest.fixture
def service(tmp_path, monkeypatch):
    """Stand in for the program with a line of Python; returns the asset and a way to run the command."""
    machine = write_machine(tmp_path)
    (tmp_path / "library").unlink()
    monkeypatch.setenv("ASSETWRIGHT_MACHINE", str(machine))
    monkeypatch.setattr(outside.shutil, "which", lambda name: sys.executable)

    def run(script, *options):
        monkeypatch.setitem(outside.SERVICES, "gpt-image", (
            outside.GPT_IMAGE, lambda program, folder: [program, "-c", script]))
        return cli.run(cli.build_parser().parse_args(
            ["image", "mace", "--subject", "a flanged mace", "--with", "gpt-image", *options]))

    return Asset(tmp_path / "library", "mace"), run


def test_the_picture_and_who_drew_it_are_recorded(service):
    asset, run = service
    assert run(DRAWS, "--wide") == asset.path / "image.png"
    step = asset.record["steps"]["image"]
    assert step["settings"]["with"] == "gpt-image"
    assert step["settings"]["size"] == [1024, 1280]
    assert "seed" not in step["settings"]
    assert step["models"] == outside.GPT_IMAGE.licences
    asked = next(asset.path.glob("work/image-*/asked.txt")).read_text()
    assert step["settings"]["prompt"] in asked
    assert "landscape" in asked


@pytest.mark.parametrize(("script", "message"), [
    ("print('no image tool here')", "no image tool here"),
    ("open('picture.png', 'w').write('oops')", "not a picture"),
    ("from PIL import Image; Image.new('RGB', (64, 64)).save('picture.png')", "only 64 x 64"),
    ("raise SystemExit(3)", "exited with 3"),
])
def test_a_failed_drawing_keeps_the_old_picture(service, script, message):
    asset, run = service
    run(DRAWS)
    before = (asset.path / "image.png").read_bytes()
    with pytest.raises(WorkerError, match=message):
        run(script)
    assert (asset.path / "image.png").read_bytes() == before


def test_a_flat_picture_is_not_made_into_a_model(service):
    _, run = service
    run(DRAWS, "--kind", "surface")
    with pytest.raises(AssetError, match="no model to make"):
        cli.run(cli.build_parser().parse_args(["make", "mace", "--height", "1"]))


def test_a_service_that_hangs_is_stopped(service, monkeypatch):
    monkeypatch.setattr(outside, "TIME_LIMIT_S", 1)
    with pytest.raises(WorkerError, match="did not finish in 1 s"):
        service[1]("import time; time.sleep(60)")


def test_a_seed_is_refused(service):
    with pytest.raises(AssetError, match="takes no --seed"):
        service[1](DRAWS, "--seed", "2")


def test_a_missing_program_is_named(service, monkeypatch, tmp_path):
    monkeypatch.setattr(outside.shutil, "which", lambda name: None)
    with pytest.raises(WorkerError, match="needs the `codex` program"):
        service[1](DRAWS)
    text = cli.run(cli.build_parser().parse_args(["tools"]))
    assert status(text, "GPT-Image") == "missing"
    assert status(text, "Z-Image") == "ready"


def test_z_image_is_the_default():
    assert cli.build_parser().parse_args(["image", "mace", "--subject", "x"]).service == "z-image"


def test_the_commands_stay_in_their_sandbox(tmp_path):
    for service, flags in (("gpt-image", {"exec", "workspace-write", "--ephemeral"}), ("nano-banana", {"--sandbox"})):
        assert flags <= set(outside.SERVICES[service][1]("program", tmp_path))
