from types import SimpleNamespace

import pytest

from assetwright import graphs, pipeline
from assetwright.library import Asset, AssetError
from assetwright.process import WorkerError


@pytest.fixture
def machine(tmp_path, monkeypatch):
    """No GPU: the server writes one file per take, and ffmpeg copies it."""
    class Server:
        def __init__(self, _python, _main, work, *, models):
            self.work, self.models = work, models

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            pass

        def run(self, graph):
            assert self.models["checkpoints"] == tmp_path / "weights" / "checkpoints"
            made = []
            for node in graph.values():
                if node["class_type"] == "SaveAudio":
                    path = self.work / f"{node['inputs']['filename_prefix']}_00001_.flac"
                    sample = graph[graph[node["inputs"]["audio"][0]]["inputs"]["samples"][0]]
                    path.write_text(str(sample["inputs"]["seed"]), encoding="utf-8")
                    made.append(path)
            return sorted(made)

    def convert(command, *, log):
        command[-1].write_bytes(command[command.index("-i") + 1].read_bytes())

    monkeypatch.setattr(pipeline, "ComfyServer", Server)
    monkeypatch.setattr(pipeline, "run_worker", convert)
    monkeypatch.setattr(pipeline, "wait_for_room", lambda _stage: None)
    return SimpleNamespace(comfy_python="python", comfy_main="main", ffmpeg="ffmpeg",
                           sound_weights=tmp_path / "weights")


def test_each_take_is_its_own_seed_and_all_are_recorded(machine, tmp_path):
    asset = Asset(tmp_path, "crypt-hound")
    folder = pipeline.make_sound(machine, asset, "growl", "a growl", seconds=2, takes=12, seed=5)
    assert [path.read_text() for path in sorted(folder.iterdir())] == [str(s) for s in range(5, 17)]
    step = asset.record["steps"]["sound-growl"]
    assert next(iter(step["files"])) == "sounds/growl_01.wav"
    assert "Stable Audio 3 Medium" in step["models"]


def test_a_rerun_replaces_only_the_same_sound(machine, tmp_path):
    asset = Asset(tmp_path, "crypt-hound")
    pipeline.make_sound(machine, asset, "growl", "a growl", takes=3)
    pipeline.make_sound(machine, asset, "growl_low", "a low growl", takes=1)
    folder = pipeline.make_sound(machine, asset, "growl", "a growl", takes=1)
    assert sorted(path.name for path in folder.iterdir()) == ["growl_01.wav", "growl_low_01.wav"]


@pytest.mark.parametrize("wrong", [{"name": "../growl"}, {"seconds": 0.5}, {"takes": 0}, {"takes": 100}, {"prompt": " "}])
def test_bad_requests_are_refused_before_anything_runs(machine, tmp_path, wrong):
    request = {"name": "growl", "prompt": "a growl", **wrong}
    with pytest.raises(AssetError):
        pipeline.make_sound(machine, Asset(tmp_path, "crypt-hound"), **request)
    assert not (tmp_path / "crypt-hound").exists()


def test_the_model_is_loaded_once_for_all_takes():
    kinds = [node["class_type"] for node in graphs.sound_graph("x", seconds=2, seeds=[1, 2, 3]).values()]
    assert kinds.count("CheckpointLoaderSimple") == 1
    assert kinds.count("KSampler") == kinds.count("SaveAudio") == 3


def test_a_failed_rerun_keeps_the_old_takes(machine, tmp_path, monkeypatch):
    asset = Asset(tmp_path, "crypt-hound")
    folder = pipeline.make_sound(machine, asset, "growl", "a growl", takes=2)

    def fail(*_args, **_kwargs):
        raise WorkerError("ffmpeg failed")

    monkeypatch.setattr(pipeline, "run_worker", fail)
    with pytest.raises(WorkerError):
        pipeline.make_sound(machine, asset, "growl", "a growl", takes=1)
    assert len(list(folder.iterdir())) == 2
