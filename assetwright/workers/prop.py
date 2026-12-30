"""Show a generated mesh from four sides and, for a prop, give it its real size and export it.

Runs inside Blender:
    blender -b --factory-startup --python-exit-code 1 -P prop.py -- <job.json>

job.json: mesh, output_dir, height_m (null to only take the pictures)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from assetwright.topology import mesh_topology
from assetwright.workers import bind

VIEWS = (0, 90, 180, 270)  # the same angles as `creature --heading`


def stand_on_floor(mesh: bpy.types.Object, height: float | None) -> Vector:
    """Scale to `height` if given, and put the origin under the middle. Returns the size."""
    corners = [Vector(corner) for corner in mesh.bound_box]
    low = Vector(map(min, zip(*corners, strict=True)))
    high = Vector(map(max, zip(*corners, strict=True)))
    scale = height / (high.z - low.z) if height else 1.0
    base = Vector(((low.x + high.x) / 2, (low.y + high.y) / 2, low.z))
    mesh.data.transform(Matrix.Scale(scale, 4) @ Matrix.Translation(-base))
    mesh.data.update()
    return (high - low) * scale


def export(mesh: bpy.types.Object, out: Path) -> None:
    mesh.name = mesh.data.name = "prop"
    bpy.ops.object.select_all(action="DESELECT")
    mesh.select_set(True)
    bpy.ops.export_scene.gltf(filepath=str(out / "prop.glb"), export_format="GLB",
                              use_selection=True, export_yup=True)
    bpy.ops.export_scene.fbx(filepath=str(out / "prop.fbx"), use_selection=True,
                             object_types={"MESH"}, path_mode="COPY", embed_textures=True)


def main() -> None:
    job = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text(encoding="utf-8"))
    out = Path(job["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mesh = bind.load_mesh(Path(job["mesh"]))
    size = stand_on_floor(mesh, job["height_m"])
    if job["height_m"]:
        export(mesh, out)
    camera = bind.setup_render(size.z)
    bpy.context.scene.render.resolution_y = bpy.context.scene.render.resolution_x
    camera.data.ortho_scale = 1.1 * max(size.z, size.to_2d().length)
    for yaw in VIEWS:
        bind.shoot(camera, size.z, yaw, out / f"view_{yaw:03d}.png")
    mesh.data.calc_loop_triangles()
    topology = mesh_topology(
        [tuple(vertex.co) for vertex in mesh.data.vertices],
        [tuple(triangle.vertices) for triangle in mesh.data.loop_triangles],
    )
    (out / "report.json").write_text(json.dumps({
        "faces": len(mesh.data.polygons),
        "size_m": [round(v, 3) for v in size],
        "topology": topology,
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
