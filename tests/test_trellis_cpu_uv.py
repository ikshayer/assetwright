"""Exercise the actual TRELLIS launch, HTTP response checks and mesh publication without a GPU."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from assetwright import comfy, graphs, pipeline, tools
from assetwright.library import Asset
from assetwright.process import WorkerError

WORKER = Path(pipeline.__file__).resolve().parent / "workers" / "trellis_cpu_uv.py"
DENIED = ["nvdiffrast", "_nvdiffrast_c", "nvdiffrec_render", "nvdiffrec"]


def receipt(size=512):
    from assetwright.workers.trellis_cpu_uv import PINS

    return {
        "schema": "assetwright.trellis-cpu-uv.v1",
        "implementation": "numba-cpu-uv-v1",
        "blocked_packages": DENIED.copy(),
        "loaded_forbidden_packages": [],
        "size": size,
        "triangles": 9723,
        "covered_texels": 150584,
        "elapsed_seconds": 2.78,
        "worker_sha256": hashlib.sha256(WORKER.read_bytes()).hexdigest(),
        "verified_sources": dict(PINS),
    }


def save_step(asset, step, name, models=None, **settings):
    path = asset.path / name
    path.write_bytes(name.encode())
    asset.finish(step, [path], models=models or {}, settings=settings, seconds=0)


@pytest.fixture
def case(tmp_path, monkeypatch):
    """Simulate the child and its transport. Leave ComfyServer and pipeline.make_mesh intact."""
    machine = SimpleNamespace(trellis_main=tmp_path / "ComfyUI" / "main.py",
                              trellis_python=tmp_path / "python.exe")
    asset = Asset(tmp_path / "library", "owl")
    asset.path.mkdir(parents=True)
    save_step(asset, "image", "image.png", kind="prop")
    save_step(asset, "cutout", "cutout.png")
    seen = SimpleNamespace(machine=machine, asset=asset, commands=[], previewed=False,
                           closed=False, report=receipt(), graph=None)

    def popen(command, **options):
        assert options["cwd"] == machine.trellis_main.parent
        seen.commands.append(command)
        seen.output = Path(command[command.index("--output-directory") + 1])
        return SimpleNamespace(poll=lambda: None, wait=lambda **kw: 0)

    def close():
        seen.closed = True

    def urlopen(request, **_kwargs):
        if isinstance(request, str):
            if request.endswith("/system_stats"):
                return io.BytesIO(b"{}")
            assert request.endswith("/history/job")
            return io.BytesIO(b'{"job":{"status":{"status_str":"success"}}}')
        assert request.full_url.endswith("/prompt")
        seen.graph = json.loads(request.data)["prompt"]
        (seen.output / "owl.glb").write_bytes(b"GLB")
        if seen.report is not None:
            text = seen.report if isinstance(seen.report, str) else json.dumps(seen.report)
            (seen.output.parent / "uv-bake.json").write_text(text, encoding="utf-8")
        return io.BytesIO(b'{"prompt_id":"job"}')

    def preview(_machine, mesh, _work, *, height_m, preview):
        assert seen.closed and height_m is None
        assert mesh.read_bytes() == b"GLB"
        seen.previewed = True
        preview.write_bytes(b"preview")
        return {"topology": {"triangles": 9723}}

    monkeypatch.setattr(pipeline, "_prop_worker", preview)
    monkeypatch.setattr(pipeline, "wait_for_room", lambda _stage: None)
    monkeypatch.setattr(comfy, "_free_port", lambda: 9888)
    monkeypatch.setattr(comfy.resources, "free_ram_gb", lambda: 12.0)
    monkeypatch.setattr(comfy, "KillOnCloseJob", lambda: SimpleNamespace(add=lambda p: None, close=close))
    monkeypatch.setattr(comfy.subprocess, "Popen", popen)
    monkeypatch.setattr(comfy.urllib.request, "urlopen", urlopen)
    return seen


@pytest.mark.parametrize(("detail", "size", "prestarted"), [
    ("low", 512, False), ("medium", 1024, True), ("high", 2048, False),
])
def test_cpu_bake_wraps_trellis_and_records_the_verified_worker(case, detail, size, prestarted):
    machine, asset = case.machine, case.asset
    case.report["size"] = size
    if prestarted:
        path = pipeline.make(machine, asset, lambda: asset.file("mesh"), detail=detail, seed=23)
    else:
        path = pipeline.make_mesh(machine, asset, detail=detail, seed=23)
    assert case.previewed and path == asset.file("mesh")
    command, = case.commands
    work = case.output.parent
    assert command[:9] == [
        str(machine.trellis_python), "-s", "-B", str(WORKER), "--report",
        str(work / "uv-bake.json"), "--worker", str(machine.trellis_main), "--",
    ]
    assert command[9:15] == ["--listen", "127.0.0.1", "--port", "9888", "--cuda-device", "0"]
    assert "--disable-all-custom-nodes" in command and "--cache-none" in command
    pos = command.index("--whitelist-custom-nodes") + 1
    assert command[pos:pos + len(graphs.TRELLIS_NODES)] == list(graphs.TRELLIS_NODES)
    assert case.graph["finish"]["inputs"]["texture_size"] == size
    step = asset.record["steps"]["mesh"]
    assert step["settings"]["uv_bake"] == case.report
    assert step["models"] == tools.TRELLIS.licences
    assert {"TRELLIS.2-4B", "DINOv3 ViT-L"} <= step["models"].keys()
    assert "nvdiff" not in json.dumps(step["models"]).lower()
    assert tools.TRELLIS.commercial == "check"


@pytest.mark.parametrize("offload", [False, True])
def test_image_and_sound_servers_start_main_directly(tmp_path, offload):
    main = tmp_path / "main.py"
    server = comfy.ComfyServer(Path("python.exe"), main, tmp_path, offload_inactive_models=offload)
    command = server._command()
    assert command[:4] == ["python.exe", "-s", "-B", str(main)]
    assert "--report" not in command and "--worker" not in command
    assert ("--disable-smart-memory" in command) == offload


@pytest.mark.parametrize("invalid", [
    None, "invalid JSON", {"schema": "wrong"}, {"implementation": "other"},
    {"worker_sha256": "0" * 64}, {"verified_sources": {"wrong": "0" * 64}},
    {"size": 2048}, {"blocked_packages": ["nvdiffrast"]},
    {"loaded_forbidden_packages": ["nvdiffrec_render.light"]},
    {"elapsed_seconds": float("nan")}, {"elapsed_seconds": -0.5},
    {"covered_texels": 512 * 512 + 1}, {"covered_texels": 0}, {"triangles": True},
])
def test_successful_comfy_graph_without_valid_bake_never_replaces_a_mesh(case, invalid):
    save_step(case.asset, "mesh", "mesh.glb", {"original": "original licence"})
    old = case.asset.record
    case.report = case.report | invalid if isinstance(invalid, dict) else invalid
    with pytest.raises(WorkerError):
        pipeline.make_mesh(case.machine, case.asset, detail="low")
    assert case.closed and not case.previewed
    assert case.asset.record == old
    assert case.asset.file("mesh").read_bytes() == b"mesh.glb"


def test_prestarted_make_rejects_changed_source_digest_even_if_every_name_is_present(case):
    sources = case.report["verified_sources"]
    sources[next(iter(sources))] = "0" * 64
    with pytest.raises(WorkerError):
        pipeline.make(case.machine, case.asset, lambda: pytest.fail("unexpected finish"), detail="low")
    assert case.closed and not case.previewed
    assert "mesh" not in case.asset.record["steps"]


def test_bake_triangle_count_must_match_the_export_seen_by_blender(case):
    case.report["triangles"] += 1
    with pytest.raises(WorkerError):
        pipeline.make_mesh(case.machine, case.asset, detail="low")
    assert case.previewed
    assert "mesh" not in case.asset.record["steps"]
    assert not (case.asset.path / "mesh.glb").exists()


def test_preexisting_report_cannot_stand_in_for_fresh_bake(case):
    work = case.asset.work("mesh")
    server = comfy.ComfyServer(case.machine.trellis_python, case.machine.trellis_main,
                               work, custom_nodes=graphs.TRELLIS_NODES)
    case.report = None
    (work / "uv-bake.json").write_text(json.dumps(receipt()), encoding="utf-8")
    graph = graphs.mesh_graph("cutout.png", detail=graphs.MESH_DETAIL["low"], seed=2)
    with pytest.raises(WorkerError), server:
        server.run(graph)


def test_reusing_historical_mesh_keeps_original_baker_and_licence(case):
    asset = case.asset
    save_step(asset, "mesh", "mesh.glb", {"nvdiffrast (texture baking)": "legacy"},
              detail="low", seed=23)
    previous = asset.record
    path = pipeline.make(case.machine, asset, lambda: asset.file("mesh"), detail="low", seed=23)
    assert path == asset.path / "mesh.glb"
    assert asset.record == previous
    assert not case.commands
