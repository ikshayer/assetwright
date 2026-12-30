from __future__ import annotations

import ctypes
import inspect
import io
import json
import math
import subprocess
import urllib.error
from pathlib import Path
from types import SimpleNamespace

import pytest

from assetwright import comfy, pipeline, resources, topology
from assetwright.library import Asset
from assetwright.process import WorkerError


def _server(work: Path, **options):
    return comfy.ComfyServer(Path("python.exe"), Path("ComfyUI/main.py"), work, **options)


def _install_fake_process(monkeypatch):
    class Child:
        returncode = None

        def poll(self):
            return None

        def wait(self, *_args, **_kwargs):
            self.returncode = 0
            return 0

    class Job:
        def add(self, _child):
            return None

        def close(self):
            return None

    child = Child()
    monkeypatch.setattr(comfy, "KillOnCloseJob", Job)
    monkeypatch.setattr(comfy.subprocess, "Popen", lambda *_args, **_kwargs: child)
    return child


def _fake_clock(monkeypatch):
    clock = {"now": 0.0}

    def sleep(seconds):
        clock["now"] += max(float(seconds), 0.25)

    monkeypatch.setattr(comfy.time, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(comfy.time, "sleep", sleep)
    return clock


def _reply(value):
    return io.BytesIO(json.dumps(value).encode("utf-8"))


def _request_url(request):
    return request.full_url if hasattr(request, "full_url") else str(request)


def test_comfy_server_defaults_and_smart_memory_flag_are_opt_in(tmp_path):
    parameters = inspect.signature(comfy.ComfyServer).parameters
    assert parameters["offload_inactive_models"].default is False
    assert parameters["startup_timeout_s"].default == 300
    assert parameters["run_timeout_s"].default == 1800
    assert parameters["ram_floor_gb"].default == 4

    base = _server(tmp_path / "base")
    enabled = _server(tmp_path / "enabled", offload_inactive_models=True)
    assert "--disable-smart-memory" not in base._command()
    assert enabled._command().count("--disable-smart-memory") == 1


def test_startup_timeout_raises_worker_error_with_log_path(tmp_path, monkeypatch):
    work = tmp_path / "startup-timeout"
    _install_fake_process(monkeypatch)
    _fake_clock(monkeypatch)
    monkeypatch.setattr(resources, "free_ram_gb", lambda: 12.0)

    def unavailable(_request, **_kwargs):
        raise urllib.error.URLError("not ready")

    monkeypatch.setattr(comfy.urllib.request, "urlopen", unavailable)
    server = _server(work, startup_timeout_s=1, run_timeout_s=10)
    with pytest.raises(WorkerError) as error, server:
        server.run({})
    assert str(work / "server.log") in str(error.value)


def test_run_timeout_raises_worker_error_with_log_path(tmp_path, monkeypatch):
    work = tmp_path / "run-timeout"
    _install_fake_process(monkeypatch)
    _fake_clock(monkeypatch)
    monkeypatch.setattr(resources, "free_ram_gb", lambda: 12.0)

    def urlopen(request, **_kwargs):
        url = _request_url(request)
        if url.endswith("/system_stats"):
            return _reply({"system": {}})
        if url.endswith("/prompt"):
            return _reply({"prompt_id": "never-finishes"})
        if url.endswith("/history/never-finishes"):
            return _reply({})
        return _reply({})

    monkeypatch.setattr(comfy.urllib.request, "urlopen", urlopen)
    server = _server(work, startup_timeout_s=10, run_timeout_s=1)
    with pytest.raises(WorkerError) as error, server:
        server.run({"1": {"class_type": "Noop", "inputs": {}}})
    assert str(work / "server.log") in str(error.value)


def test_low_ram_during_prompt_polling_fails_the_run(tmp_path, monkeypatch):
    work = tmp_path / "low-ram"
    _install_fake_process(monkeypatch)
    _fake_clock(monkeypatch)
    prompt_sent = {"value": False}
    history_polls = {"count": 0}
    monkeypatch.setattr(resources, "free_ram_gb", lambda: 3.5 if prompt_sent["value"] else 12.0)

    def urlopen(request, **_kwargs):
        url = _request_url(request)
        if url.endswith("/system_stats"):
            return _reply({"system": {}})
        if url.endswith("/prompt"):
            prompt_sent["value"] = True
            return _reply({"prompt_id": "low-ram-run"})
        if url.endswith("/history/low-ram-run"):
            history_polls["count"] += 1
            if history_polls["count"] == 1:
                return _reply({})
            return _reply({
                "low-ram-run": {
                    "status": {"status_str": "success"},
                    "outputs": {},
                }
            })
        return _reply({})

    monkeypatch.setattr(comfy.urllib.request, "urlopen", urlopen)
    server = _server(work, startup_timeout_s=10, run_timeout_s=10)
    with pytest.raises(WorkerError, match="(?i)(ram|memory|gb|gib)"), server:
        server.run({"1": {"class_type": "Noop", "inputs": {}}})


def test_zero_ram_floor_disables_the_ram_abort(tmp_path, monkeypatch):
    work = tmp_path / "ram-floor-disabled"
    _install_fake_process(monkeypatch)
    _fake_clock(monkeypatch)
    monkeypatch.setattr(resources, "free_ram_gb", lambda: 0.1)

    def urlopen(request, **_kwargs):
        url = _request_url(request)
        if url.endswith("/system_stats"):
            return _reply({"system": {}})
        if url.endswith("/prompt"):
            return _reply({"prompt_id": "allowed-low-ram"})
        if url.endswith("/history/allowed-low-ram"):
            return _reply({
                "allowed-low-ram": {
                    "status": {"status_str": "success"},
                    "outputs": {},
                }
            })
        return _reply({})

    monkeypatch.setattr(comfy.urllib.request, "urlopen", urlopen)
    server = _server(work, startup_timeout_s=10, run_timeout_s=10, ram_floor_gb=0)
    with server:
        assert server.run({"1": {"class_type": "Noop", "inputs": {}}}) == []


def test_each_run_returns_only_its_own_new_output_files(tmp_path, monkeypatch):
    work = tmp_path / "sequential-runs"
    output = work / "output"
    output.mkdir(parents=True)
    stale = output / "old-file.png"
    stale.write_bytes(b"old")
    _install_fake_process(monkeypatch)
    _fake_clock(monkeypatch)
    monkeypatch.setattr(resources, "free_ram_gb", lambda: 12.0)
    prompts = {"count": 0}
    written = set()

    def urlopen(request, **_kwargs):
        url = _request_url(request)
        if url.endswith("/system_stats"):
            return _reply({"system": {}})
        if url.endswith("/prompt"):
            prompts["count"] += 1
            prompt_id = f"prompt-{prompts['count']}"
            return _reply({"prompt_id": prompt_id})
        if "/history/" in url:
            prompt_id = url.rsplit("/", 1)[-1]
            index = int(prompt_id.rsplit("-", 1)[-1])
            filename = f"take-{index}.png"
            if prompt_id not in written:
                (output / filename).write_bytes(f"take {index}".encode())
                written.add(prompt_id)
            return _reply({
                prompt_id: {
                    "status": {"status_str": "success"},
                    "outputs": {
                        "1": {"images": [{"filename": filename, "subfolder": "", "type": "output"}]}
                    },
                }
            })
        return _reply({})

    monkeypatch.setattr(comfy.urllib.request, "urlopen", urlopen)
    server = _server(work, startup_timeout_s=10, run_timeout_s=10)
    with server:
        first = server.run({"1": {"class_type": "Noop", "inputs": {}}})
        second = server.run({"1": {"class_type": "Noop", "inputs": {}}})
    assert first == [output / "take-1.png"]
    assert second == [output / "take-2.png"]
    assert stale not in first and stale not in second


def test_existing_sound_admission_still_precedes_server_start(tmp_path, monkeypatch):
    events = []

    class Server:
        def __init__(self, _python, _main, work, **_kwargs):
            self.work = work

        def __enter__(self):
            events.append("server-start")
            return self

        def __exit__(self, *_exc):
            events.append("server-stop")

        def run(self, graph):
            output = self.work / "output"
            output.mkdir(parents=True, exist_ok=True)
            for node in graph.values():
                if node["class_type"] == "SaveAudio":
                    path = output / f"{node['inputs']['filename_prefix']}_00001_.flac"
                    path.write_bytes(b"audio")
                    return [path]
            return []

    def convert(command, *, log):
        destination = Path(command[-1])
        source = Path(command[command.index("-i") + 1])
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(source.read_bytes())

    monkeypatch.setattr(pipeline, "wait_for_room", lambda stage: events.append(f"admission:{stage}"))
    monkeypatch.setattr(pipeline, "ComfyServer", Server)
    monkeypatch.setattr(pipeline, "run_worker", convert)
    machine = SimpleNamespace(
        comfy_python=Path("python.exe"),
        comfy_main=Path("ComfyUI/main.py"),
        ffmpeg=Path("ffmpeg.exe"),
        sound_weights=tmp_path / "weights",
    )
    pipeline.make_sound(machine, Asset(tmp_path / "library", "recorder"), "click", "a click", takes=1)
    assert events.index("admission:sound") < events.index("server-start")


def test_mesh_topology_welds_exact_positions_and_groups_boundaries():
    vertices = [
        (0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (2.0, 2.0, 0.0),
        (0.0, 0.0, 0.0), (2.0, 2.0, 0.0), (0.0, 2.0, 0.0),
        (10.0, 0.0, 0.0), (11.0, 0.0, 0.0), (10.0, 1.0, 0.0),
    ]
    triangles = [(0, 1, 2), (3, 4, 5), (6, 7, 8)]

    result = topology.mesh_topology(vertices, triangles)

    assert result["boundary_edges"] == 7
    assert result["nonmanifold_edges"] == 0
    assert result["collapsed_triangles"] == 0
    groups = result["boundary_groups"]
    assert len(groups) == 2
    assert result["largest_boundary_span_relative"] == pytest.approx(math.sqrt(8 / 125))


def test_collapsed_faces_keep_non_self_edge_incidence():
    vertices = [
        (0.0, 0.0, 0.0), (2.0, 0.0, 0.0),
        (1.0, 1.0, 0.0), (1.0, -1.0, 0.0),
    ]
    # The first two triangles share edge (0, 1) twice. The collapsed face
    # (0, 0, 1) contributes two more non-self uses of that edge.
    triangles = [(0, 1, 2), (1, 0, 3), (0, 0, 1)]

    result = topology.mesh_topology(vertices, triangles)

    assert result["collapsed_triangles"] == 1
    assert result["nonmanifold_edges"] == 1
    assert result["boundary_edges"] == 4


def test_closed_mesh_has_zero_boundary_span():
    vertices = [
        (0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
    ]
    triangles = [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)]

    result = topology.mesh_topology(vertices, triangles)

    assert result["boundary_edges"] == 0
    assert not result["boundary_groups"]
    assert result["largest_boundary_span_relative"] == 0



def _install_fake_kernel_memory(monkeypatch, *, free_gib=16, total_gib=24):
    class Kernel32:
        def GlobalMemoryStatusEx(self, pointer):
            status = ctypes.cast(pointer, ctypes.POINTER(resources._MemoryStatus)).contents
            status.free_physical = int(free_gib * 2**30)
            status.total_physical = int(total_gib * 2**30)
            return 1

    monkeypatch.setattr(resources.ctypes, "windll", SimpleNamespace(kernel32=Kernel32()))


def test_invalid_nvidia_smi_measurements_are_rejected(tmp_path, monkeypatch):
    _install_fake_kernel_memory(monkeypatch)

    def invalid_measurement(stdout):
        def run(command, **_kwargs):
            assert any("--query-gpu=memory.free,memory.total" in part for part in command)
            return SimpleNamespace(stdout=stdout)
        return run

    for stdout in ("NaN, 12288\n", "9000, 8192\n"):
        monkeypatch.setattr(resources.subprocess, "run", invalid_measurement(stdout))
        with pytest.raises(WorkerError):
            resources.free_room()


def test_nvidia_smi_failure_is_a_worker_error(monkeypatch):
    _install_fake_kernel_memory(monkeypatch)

    def fail(command, **_kwargs):
        raise subprocess.CalledProcessError(1, command, stderr="nvidia-smi failed")

    monkeypatch.setattr(resources.subprocess, "run", fail)
    with pytest.raises(WorkerError):
        resources.free_room()


def test_impossible_gpu_capacity_fails_before_waiting(monkeypatch):
    _install_fake_kernel_memory(monkeypatch, free_gib=16, total_gib=24)

    def insufficient_gpu(command, **_kwargs):
        assert any("--query-gpu=memory.free,memory.total" in part for part in command)
        return SimpleNamespace(stdout="7168, 7168\n")  # total is below image's 8 GiB need

    monkeypatch.setattr(resources.subprocess, "run", insufficient_gpu)
    turns = []

    def unexpected_sleep(_seconds):
        pytest.fail("an impossible device capacity must fail before polling sleep")

    with pytest.raises(WorkerError):
        resources.wait_for_room(
            "image",
            turn=lambda _say: turns.append("admitted"),
            measure=resources.free_room,
            sleep=unexpected_sleep,
        )
    assert turns == ["admitted"]


def test_make_closes_comfy_before_blender_preview(tmp_path, monkeypatch):
    events = []
    asset = Asset(tmp_path / "library", "owl")

    def record_asset_file(step, filename, content, settings):
        work = asset.work(step)
        source = work / filename
        source.write_bytes(content)
        installed = asset.install({asset.path / filename: source})
        asset.finish(step, installed, seconds=0.0, settings=settings, models={})

    record_asset_file("image", "image.png", b"reference", {"kind": "object"})
    record_asset_file("cutout", "cutout.png", b"cutout", {})

    class Server:
        def __init__(self, _python, _main, work, **_kwargs):
            self.work = work

        def __enter__(self):
            events.append("server-start")
            (self.work / "input").mkdir(parents=True, exist_ok=True)
            (self.work / "output").mkdir(parents=True, exist_ok=True)
            return self

        def __exit__(self, *_exc):
            events.append("server-shutdown")

        def run(self, _graph):
            self.uv_bake = {"implementation": "mock"}
            output = self.work / "output" / "mesh.glb"
            output.write_bytes(b"mesh")
            return [output]

    def prop_worker(_machine, _mesh, _work, *, height_m, preview):
        assert height_m is None
        events.append("blender-preview")
        preview.write_bytes(b"preview")
        return {}

    monkeypatch.setattr(pipeline, "wait_for_room", lambda _stage: None)
    monkeypatch.setattr(pipeline, "ComfyServer", Server)
    monkeypatch.setattr(pipeline, "_prop_worker", prop_worker)
    machine = SimpleNamespace(
        trellis_python=Path("python.exe"),
        trellis_main=Path("ComfyUI/main.py"),
    )
    result = pipeline.make(
        machine,
        asset,
        lambda: events.append("finish") or asset.path / "mesh.glb",
        detail="medium",
        seed=1,
    )

    assert result == asset.path / "mesh.glb"
    assert events.index("server-shutdown") < events.index("blender-preview")
    assert events.index("blender-preview") < events.index("finish")
