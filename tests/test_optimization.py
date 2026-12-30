"""Regression tests for independent settings, image batches, and asset freshness."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from assetwright import cli, pipeline
from assetwright.config import ConfigError, missing_paths, read_machine
from assetwright.library import Asset, AssetError
from assetwright.process import WorkerError
from tests.test_tools import write_machine


def configured_machine(tmp_path, monkeypatch, *, offload=None):
    path = write_machine(tmp_path)
    library = tmp_path / "library"
    library.unlink()
    library.mkdir()
    if offload is not None:
        text = path.read_text(encoding="utf-8")
        marker = "[comfyui]\n"
        assert text.count(marker) == 1
        text = text.replace(
            marker,
            marker + f"offload_inactive_models = {str(offload).lower()}\n",
            1,
        )
        path.write_text(text, encoding="utf-8")
    monkeypatch.setenv("ASSETWRIGHT_MACHINE", str(path))
    return read_machine(path), library, path


def image_args(name, *options):
    return ["image", name, "--kind", "prop", "--subject", "a test prop", *options]


def run_image(name, *options):
    return cli.run(cli.build_parser().parse_args(image_args(name, *options)))


def save_nodes(graph, class_type):
    return [
        node["inputs"]
        for node in graph.values()
        if isinstance(node, dict) and node.get("class_type") == class_type
    ]


def graph_seed(graph):
    values = [
        inputs[key]
        for node in graph.values()
        if isinstance(node, dict)
        for inputs in [node.get("inputs", {})]
        if isinstance(inputs, dict)
        for key in ("seed", "noise_seed")
        if type(inputs.get(key)) is int
    ]
    assert len(values) == 1
    return values[0]


def graph_size(graph):
    for node in graph.values():
        inputs = node.get("inputs", {}) if isinstance(node, dict) else {}
        width, height = inputs.get("width"), inputs.get("height")
        if type(width) is int and type(height) is int and width > 0 and height > 0:
            return width, height
    return 64, 64


class ComfyFactory:
    def __init__(self):
        self.instances = []
        self.image_mode = "ok"
        self.raise_on_run = False
        self.omit_audio_indices = set()
        self.on_run = None

    def __call__(self, *args, **kwargs):
        work = args[2] if len(args) >= 3 else kwargs["work"]
        server = FakeComfyServer(self, Path(work), kwargs)
        self.instances.append(server)
        return server


class FakeComfyServer:
    def __init__(self, factory, work, kwargs):
        self.factory = factory
        self.work = work
        self.kwargs = kwargs
        self.models = kwargs.get("models")
        self.graphs = []
        self.entered = False
        self.closed = False
        self.active_runs = 0
        self.output_index = 0

    def __enter__(self):
        self.entered = True
        return self

    def __exit__(self, *_exc):
        self.closed = True

    def _write_image(self, prefix, *, index, extension="png"):
        width, height = graph_size(self.graphs[-1])
        path = self.work / f"{prefix}_0000{index + 1}_.{extension}"
        path.parent.mkdir(parents=True, exist_ok=True)
        color = ((43 * self.output_index) % 256, (89 + 37 * self.output_index) % 256, 211)
        self.output_index += 1
        image = Image.new("RGB", (width, height), color)
        image.save(path, format="JPEG" if extension == "jpg" else "PNG")
        return path

    def run(self, graph):
        assert self.entered and not self.closed
        assert self.active_runs == 0
        self.active_runs += 1
        self.graphs.append(graph)
        try:
            if self.factory.on_run is not None:
                self.factory.on_run(self)
            if self.factory.raise_on_run:
                raise WorkerError("fake Comfy generation failed")

            image_outputs = save_nodes(graph, "SaveImage")
            if image_outputs:
                assert len(image_outputs) == 1
                if self.factory.image_mode == "none":
                    return []
                prefix = image_outputs[0]["filename_prefix"]
                if self.factory.image_mode == "wrong-extension":
                    return [self._write_image(prefix, index=0, extension="jpg")]
                made = [self._write_image(prefix, index=0)]
                if self.factory.image_mode == "two":
                    made.append(self._write_image(prefix, index=1))
                return made

            audio_outputs = save_nodes(graph, "SaveAudio")
            assert audio_outputs
            made = []
            for index, inputs in enumerate(audio_outputs):
                if index in self.factory.omit_audio_indices:
                    continue
                path = self.work / f"{inputs['filename_prefix']}_00001_.flac"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(f"flac take {index}".encode())
                made.append(path)
            return made
        finally:
            self.active_runs -= 1


def record_file(asset, step, relative, content, *, settings=None, models=None):
    path = asset.path / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    asset.finish(
        step,
        [path],
        seconds=0,
        settings={} if settings is None else settings,
        models={} if models is None else models,
    )
    return path


def test_machine_default_is_true_and_missing_paths_ignores_boolean(tmp_path, monkeypatch):
    machine, _library, _path = configured_machine(tmp_path, monkeypatch)
    assert machine.offload_inactive_models is True
    assert list(missing_paths(machine)) == []


@pytest.mark.parametrize("toml_value", ['"true"', "1", "0", "[]"])
def test_machine_offload_setting_requires_a_toml_boolean(tmp_path, monkeypatch, toml_value):
    path = write_machine(tmp_path)
    text = path.read_text(encoding="utf-8")
    marker = "[comfyui]\n"
    assert text.count(marker) == 1
    path.write_text(
        text.replace(marker, marker + f"offload_inactive_models = {toml_value}\n", 1),
        encoding="utf-8",
    )
    monkeypatch.setenv("ASSETWRIGHT_MACHINE", str(path))
    with pytest.raises(ConfigError):
        read_machine(path)


@pytest.mark.parametrize("offload", [True, False])
def test_image_variants_use_one_server_sequential_seeds_and_record_settings(
    tmp_path, monkeypatch, offload
):
    _machine, library, _path = configured_machine(tmp_path, monkeypatch, offload=offload)
    factory = ComfyFactory()
    monkeypatch.setattr(pipeline, "ComfyServer", factory)
    monkeypatch.setattr(pipeline, "wait_for_room", lambda _stage: None)

    result = run_image("mace", "--variants", "3", "--seed", "41")
    names = [f"mace-{index:02d}" for index in range(1, 4)]
    expected = [str(Asset(library, name).path / "image.png") for name in names]
    assert result.splitlines() == expected

    assert len(factory.instances) == 1
    server = factory.instances[0]
    assert server.closed
    assert len(server.graphs) == 3
    assert [graph_seed(graph) for graph in server.graphs] == [41, 42, 43]
    assert server.kwargs.get("offload_inactive_models") is offload

    hashes = []
    for index, name in enumerate(names, start=41):
        asset = Asset(library, name)
        image_path = asset.path / "image.png"
        hashes.append(hashlib.sha256(image_path.read_bytes()).hexdigest())
        step = asset.record["steps"]["image"]
        assert step["settings"]["seed"] == index
        assert step["settings"]["offload_inactive_models"] is offload
        assert step["files"]["image.png"] == hashes[-1]
        assert asset.current("image")
    assert len(set(hashes)) == 3

    # A work directory under the unsuffixed name is allowed, but it is not an image asset.
    base = library / "mace"
    assert not (base / "image.png").exists()
    assert not (base / "asset.json").exists()

    before = {name: (library / name / "image.png").read_bytes() for name in names}
    with pytest.raises(AssetError):
        run_image("mace", "--variants", "3", "--seed", "41")
    assert len(factory.instances) == 1
    assert {name: (library / name / "image.png").read_bytes() for name in names} == before


@pytest.mark.parametrize("options", [(), ("--variants", "1")])
def test_one_local_image_keeps_the_existing_asset_path(tmp_path, monkeypatch, options):
    _machine, library, _path = configured_machine(tmp_path, monkeypatch)
    factory = ComfyFactory()
    monkeypatch.setattr(pipeline, "ComfyServer", factory)
    monkeypatch.setattr(pipeline, "wait_for_room", lambda _stage: None)

    result = run_image("single", "--seed", "9", *options)
    target = library / "single" / "image.png"
    assert Path(result) == target
    assert target.is_file()
    assert not (library / "single-01").exists()
    assert len(factory.instances) == 1
    assert factory.instances[0].closed
    assert len(factory.instances[0].graphs) == 1


@pytest.mark.parametrize("mode", ["none", "two", "wrong-extension"])
def test_each_local_image_requires_one_png_before_install(
    tmp_path, monkeypatch, mode
):
    _machine, library, _path = configured_machine(tmp_path, monkeypatch)
    factory = ComfyFactory()
    monkeypatch.setattr(pipeline, "ComfyServer", factory)
    monkeypatch.setattr(pipeline, "wait_for_room", lambda _stage: None)

    # Start with a valid image to prove a failed rerun cannot replace it.
    run_image("mace", "--seed", "7")
    target = library / "mace" / "image.png"
    old_bytes = target.read_bytes()
    factory.image_mode = mode
    with pytest.raises((AssetError, WorkerError)):
        run_image("mace", "--seed", "8")
    assert target.read_bytes() == old_bytes
    assert all(server.closed for server in factory.instances)


def test_a_comfy_failure_closes_its_server(tmp_path, monkeypatch):
    _machine, library, _path = configured_machine(tmp_path, monkeypatch)
    factory = ComfyFactory()
    factory.raise_on_run = True
    monkeypatch.setattr(pipeline, "ComfyServer", factory)
    monkeypatch.setattr(pipeline, "wait_for_room", lambda _stage: None)

    with pytest.raises(WorkerError, match="fake Comfy generation failed"):
        run_image("mace", "--seed", "4")
    assert len(factory.instances) == 1
    assert factory.instances[0].closed
    assert not (library / "mace" / "image.png").exists()


def test_a_collision_during_generation_never_clobbers_the_competing_variant(
    tmp_path, monkeypatch
):
    _machine, library, _path = configured_machine(tmp_path, monkeypatch)
    factory = ComfyFactory()
    monkeypatch.setattr(pipeline, "ComfyServer", factory)
    monkeypatch.setattr(pipeline, "wait_for_room", lambda _stage: None)
    competitor = {}

    def create_competing_image(server):
        if len(server.graphs) < 2 or competitor:
            return
        asset = Asset(library, "batch-02")
        asset.path.mkdir(parents=True, exist_ok=True)
        image_path = asset.path / "image.png"
        Image.new("RGB", (8, 8), (9, 7, 5)).save(image_path)
        asset.finish(
            "image",
            [image_path],
            seconds=0,
            settings={"owner": "external-image-job"},
            models={"source": "own work"},
        )
        competitor["bytes"] = image_path.read_bytes()
        competitor["record"] = json.loads((asset.path / "asset.json").read_text(encoding="utf-8"))

    factory.on_run = create_competing_image
    with pytest.raises(AssetError):
        run_image("batch", "--variants", "2", "--seed", "20")

    first = Asset(library, "batch-01")
    assert first.current("image")
    assert first.record["steps"]["image"]["settings"]["seed"] == 20
    target = library / "batch-02"
    assert (target / "image.png").read_bytes() == competitor["bytes"]
    assert json.loads((target / "asset.json").read_text(encoding="utf-8")) == competitor["record"]
    assert all(server.closed for server in factory.instances)
    assert not (library / "batch-03").exists()
    assert not (library / "batch" / "image.png").exists()
    assert not (library / "batch" / "asset.json").exists()


def test_variants_reject_file_inputs_and_unsafe_names_before_launch(tmp_path, monkeypatch):
    _machine, library, _path = configured_machine(tmp_path, monkeypatch)
    factory = ComfyFactory()
    monkeypatch.setattr(pipeline, "ComfyServer", factory)
    monkeypatch.setattr(pipeline, "wait_for_room", lambda _stage: None)
    source = tmp_path / "source.png"
    Image.new("RGB", (8, 8), (1, 2, 3)).save(source)

    file_args = ["image", "from-file", "--file", str(source), "--licence", "own work",
                 "--variants", "2"]
    with pytest.raises((AssetError, SystemExit)):
        cli.run(cli.build_parser().parse_args(file_args))
    with pytest.raises(AssetError):
        run_image("../outside", "--variants", "2")
    assert not factory.instances
    assert not (library / "from-file-01").exists()
    assert not (tmp_path / "outside-01").exists()


def test_audio_requires_all_flac_takes_before_replacing_old_takes(tmp_path, monkeypatch):
    machine, library, _path = configured_machine(tmp_path, monkeypatch)
    factory = ComfyFactory()
    monkeypatch.setattr(pipeline, "ComfyServer", factory)
    monkeypatch.setattr(pipeline, "wait_for_room", lambda _stage: None)

    def convert(command, *, log):
        source = Path(command[command.index("-i") + 1])
        target = Path(command[-1])
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())

    monkeypatch.setattr(pipeline, "run_worker", convert)
    asset = Asset(library, "hound")
    folder = pipeline.make_sound(machine, asset, "growl", "a growl", takes=3, seed=3)
    before = {path.name: path.read_bytes() for path in folder.iterdir()}

    factory.omit_audio_indices = {1}
    with pytest.raises((AssetError, WorkerError)):
        pipeline.make_sound(machine, asset, "growl", "a growl", takes=3, seed=4)
    assert {path.name: path.read_bytes() for path in folder.iterdir()} == before
    assert all(server.closed for server in factory.instances)


def test_image_server_is_not_warmed_or_reused_by_sound_stage(tmp_path, monkeypatch):
    machine, library, _path = configured_machine(tmp_path, monkeypatch)
    factory = ComfyFactory()
    monkeypatch.setattr(pipeline, "ComfyServer", factory)
    monkeypatch.setattr(pipeline, "wait_for_room", lambda _stage: None)
    monkeypatch.setattr(
        pipeline,
        "run_worker",
        lambda command, *, log: Path(command[-1]).write_bytes(
            Path(command[command.index("-i") + 1]).read_bytes()
        ),
    )

    run_image("mace", "--seed", "1")
    assert len(factory.instances) == 1
    first = factory.instances[0]
    assert first.closed

    pipeline.make_sound(
        machine, Asset(library, "mace"), "click", "a single click", takes=1, seed=10
    )
    assert len(factory.instances) == 2
    assert factory.instances[1] is not first
    assert all(server.closed for server in factory.instances)


def test_same_asset_image_input_is_not_copied_over_itself_and_is_rerecorded(
    tmp_path, monkeypatch
):
    _machine, library, _path = configured_machine(tmp_path, monkeypatch)
    asset = Asset(library, "same")
    asset.path.mkdir(parents=True, exist_ok=True)
    image_path = asset.path / "image.png"
    Image.new("RGB", (16, 16), (1, 2, 3)).save(image_path)
    asset.finish(
        "image", [image_path], seconds=0, settings={"licence": "own work"}, models={}
    )

    Image.new("RGB", (16, 16), (31, 17, 9)).save(image_path)
    edited = image_path.read_bytes()
    result = cli.run(
        cli.build_parser().parse_args(
            ["image", "same", "--file", str(image_path), "--licence", "own work"]
        )
    )

    assert Path(result) == image_path
    assert image_path.read_bytes() == edited
    updated = Asset(library, "same")
    assert updated.current("image")
    assert updated.record["steps"]["image"]["files"]["image.png"] == hashlib.sha256(edited).hexdigest()


@pytest.mark.parametrize("include_cutout", [False, True])
def test_current_and_file_check_outputs_and_recorded_upstream_but_ignore_unrecorded_files(
    tmp_path, include_cutout
):
    asset = Asset(tmp_path, "freshness")
    asset.path.mkdir(parents=True, exist_ok=True)
    image = record_file(asset, "image", "inputs/image.png", b"image-v1", settings={"kind": "prop"})
    if include_cutout:
        record_file(asset, "cutout", "cutout.png", b"cutout-v1")
    mesh = record_file(
        asset,
        "mesh",
        "generated/mesh.glb",
        b"mesh-v1",
        settings={"detail": "high", "subject": "prop"},
        models={"TRELLIS.2": "license"},
    )
    scratch = asset.path / "generated" / "unrecorded.txt"
    scratch.write_text("unrecorded ancestor contents", encoding="utf-8")
    assert asset.current("mesh")
    assert asset.file("mesh") == mesh

    scratch.write_text("changed but not recorded", encoding="utf-8")
    assert asset.file("mesh") == mesh

    mesh.write_bytes(b"mesh-edited")
    assert not asset.current("mesh")
    with pytest.raises(AssetError):
        asset.file("mesh")
    mesh.write_bytes(b"mesh-v1")
    assert asset.current("mesh")

    image.write_bytes(b"image-v2")
    assert not asset.current("mesh")
    with pytest.raises(AssetError):
        asset.file("mesh")


def test_standalone_mesh_edit_can_be_rerigged_and_invalidates_downstream_steps(
    tmp_path, monkeypatch
):
    asset = Asset(tmp_path, "hound")
    asset.path.mkdir(parents=True, exist_ok=True)
    mesh = record_file(asset, "mesh", "mesh.glb", b"mesh-v1")
    prop = record_file(asset, "prop", "prop.glb", b"old-prop")
    assert asset.current("mesh") and asset.current("prop")

    mesh.write_bytes(b"manually edited standalone mesh")
    assert not asset.current("mesh")
    assert asset.file("mesh") == mesh

    ran = []

    def run_worker(command, *, log, **_kwargs):
        if "--seed" in command:
            ran.append("skeleton")
            Path(command[5]).write_bytes(b"skeleton")
            return
        job = json.loads(Path(command[-1]).read_text(encoding="utf-8"))
        ran.append(job)
        output = Path(job["output_dir"])
        output.mkdir(parents=True, exist_ok=True)
        for name in ("character.glb", "character.fbx", "character.blend"):
            (output / name).write_bytes(b"rigged")
        clips = {"walk": {}} if job["clip_file"] else {}
        (output / "rig_report.json").write_text(
            json.dumps({"clips": clips}), encoding="utf-8"
        )

    monkeypatch.setattr(pipeline, "run_worker", run_worker)
    monkeypatch.setattr(pipeline, "wait_for_room", lambda _stage: None)
    monkeypatch.setattr(pipeline, "contact_sheet", lambda _rows, target: target.write_bytes(b"x"))
    source, weights = tmp_path / "skintokens-source", tmp_path / "skintokens-weights"
    source.mkdir()
    weights.mkdir()
    (source / "predictor.py").write_bytes(b"SkinTokens source")
    (weights / "model.ckpt").write_bytes(b"SkinTokens weights")
    python = tmp_path / "creature-python.exe"
    python.write_bytes(b"python fixture")
    machine = SimpleNamespace(
        creature_python=python,
        skintokens_source=source,
        skintokens_weights=weights,
        blender=tmp_path / "blender.exe",
    )

    pipeline.rig_creature(machine, asset)
    assert ran
    assert asset.current("rig")
    assert not asset.current("prop")
    assert prop.read_bytes() == b"old-prop"

    unrecorded = asset.path / "notes.txt"
    unrecorded.write_text("not an input", encoding="utf-8")
    assert asset.file("rig").is_file()

    mesh.write_bytes(b"second manual mesh edit")
    assert not asset.current("rig")
    with pytest.raises(AssetError):
        asset.file("rig")




def test_finish_rejects_rig_if_standalone_mesh_changes_after_read(tmp_path):
    asset = Asset(tmp_path, "hound")
    asset.path.mkdir(parents=True, exist_ok=True)
    mesh = record_file(asset, "mesh", "mesh.glb", b"mesh-v1")
    mesh.write_bytes(b"manual edit before rig")
    assert not asset.current("mesh")
    assert asset.file("mesh") == mesh

    rig = asset.path / "character.glb"
    rig.write_bytes(b"rig made from the first edited mesh")
    mesh.write_bytes(b"manual edit while rig was being made")
    with pytest.raises(AssetError):
        asset.finish("rig", [rig], seconds=0, settings={}, models={})
    assert "rig" not in asset.record["steps"]


def test_changed_generated_mesh_is_not_current_or_directly_reusable(tmp_path):
    asset = Asset(tmp_path, "generated")
    asset.path.mkdir(parents=True, exist_ok=True)
    mesh = record_file(
        asset,
        "mesh",
        "mesh.glb",
        b"generated-v1",
        settings={"detail": "high", "subject": "generated prop"},
        models={"TRELLIS.2": "recorded license"},
    )
    assert asset.current("mesh")
    mesh.write_bytes(b"generated-edited")
    assert not asset.current("mesh")
    with pytest.raises(AssetError):
        asset.file("mesh")


def test_finish_preserves_multifile_order_and_failed_hashes_do_not_replace_record(
    tmp_path,
):
    asset = Asset(tmp_path, "multifile")
    asset.path.mkdir(parents=True, exist_ok=True)
    first = asset.path / "z-first.glb"
    second = asset.path / "a-second.fbx"
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    asset.finish("mesh", [first, second], seconds=0, settings={}, models={})
    step = asset.record["steps"]["mesh"]
    assert list(step["files"]) == ["z-first.glb", "a-second.fbx"]
    assert step["files"]["z-first.glb"] == hashlib.sha256(b"first").hexdigest()
    assert step["files"]["a-second.fbx"] == hashlib.sha256(b"second").hexdigest()

    before_record = json.loads(json.dumps(asset.record))
    before_file = (asset.path / "asset.json").read_bytes()
    missing = asset.path / "missing.fbx"
    with pytest.raises((AssetError, OSError)):
        asset.finish("mesh", [first, missing], seconds=0, settings={"detail": "new"}, models={})
    assert asset.record == before_record
    assert (asset.path / "asset.json").read_bytes() == before_file
