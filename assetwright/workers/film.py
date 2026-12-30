"""Render a rigged character's clips as numbered frames, ready to be encoded as a video.

Runs inside Blender:
    blender -b <character.blend> --python-exit-code 1 -P film.py -- <job.json>

job.json: output_dir, size, fps, clips [{name, loop}]
"""

from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path

import bpy
from mathutils import Vector

LOOP_SECONDS = 5  # looping clips repeat for about this long while the camera circles once
ONE_SHOT_YAWS = (30, -40, 90)  # one-shot clips play once from each side
HOLD = 12  # frames to rest on the last pose of a one-shot clip
LENS = 66


def material(name: str, colour: tuple[float, float, float], roughness: float) -> bpy.types.Material:
    result = bpy.data.materials.new(name)
    result.use_nodes = True
    shader = result.node_tree.nodes["Principled BSDF"]
    shader.inputs["Base Color"].default_value = (*colour, 1)
    shader.inputs["Roughness"].default_value = roughness
    return result


def build_stage(size: int, fps: int, height: float) -> bpy.types.Object:
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = scene.render.resolution_y = size
    scene.render.resolution_percentage = 100
    scene.render.fps = fps
    scene.eevee.taa_render_samples = 24
    scene.render.image_settings.compression = 0  # the frames are deleted once encoded
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.exposure = 0.6
    scene.world = bpy.data.worlds.new("stage")
    scene.world.use_nodes = True
    scene.world.node_tree.nodes["Background"].inputs[0].default_value = (0.30, 0.31, 0.34, 1)
    bpy.ops.mesh.primitive_plane_add(size=60 * height)
    bpy.context.object.data.materials.append(material("floor", (0.045, 0.045, 0.05), 0.9))
    for name, energy, turn in (("key", 5.0, (50, 0, 35)), ("fill", 2.0, (65, 0, -70)),
                               ("rim", 4.0, (60, 0, 200))):
        sun = bpy.data.objects.new(name, bpy.data.lights.new(name, "SUN"))
        sun.data.energy = energy
        sun.data.angle = math.radians(8)
        sun.rotation_euler = [math.radians(a) for a in turn]
        scene.collection.objects.link(sun)
    camera = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    camera.data.lens = LENS
    scene.collection.objects.link(camera)
    scene.camera = camera
    return camera


def covered(body: bpy.types.Object, frames: range) -> tuple[Vector, float]:
    """The middle of everywhere the body goes during a clip, and how much height it needs."""
    low, high = Vector((math.inf,) * 3), Vector((-math.inf,) * 3)
    for frame in frames:
        bpy.context.scene.frame_set(frame)
        shown = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
        for vertex in list(shown.data.vertices)[::7]:  # its bound_box ignores the skeleton
            point = shown.matrix_world @ vertex.co
            low = Vector(map(min, low, point))
            high = Vector(map(max, high, point))
    size = high - low
    return (low + high) / 2, max(size.z, 0.72 * math.hypot(size.x, size.y))


def aim(camera: bpy.types.Object, target: Vector, height: float, yaw: float) -> None:
    """Look at `target` from `yaw` degrees; 0 is the front."""
    angle, distance = math.radians(yaw), 2.6 * height
    camera.location = target + Vector((distance * math.sin(angle), -distance * math.cos(angle),
                                       height * 0.25))
    camera.rotation_euler = (target - camera.location).to_track_quat("-Z", "Y").to_euler()


def schedule(length: int, loop: bool, fps: int) -> list[tuple[int, float]]:
    """(clip frame, camera yaw) for every video frame."""
    if loop:
        # The last frame of a loop repeats the first, so it is left out.
        cycle = list(range(max(1, length)))
        total = max(1, round(LOOP_SECONDS * fps / len(cycle))) * len(cycle)
        return [(cycle[i % len(cycle)], 30 + 360 * i / total) for i in range(total)]
    once = [*range(length + 1), *[length] * HOLD]
    return [(frame, yaw) for yaw in ONE_SHOT_YAWS for frame in once]


def main() -> None:
    job = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text(encoding="utf-8"))
    armature = next(obj for obj in bpy.data.objects if obj.type == "ARMATURE")
    body = next(obj for obj in bpy.data.objects if obj.type == "MESH")
    height = max((body.matrix_world @ Vector(corner)).z for corner in body.bound_box)
    camera = build_stage(job["size"], job["fps"], height)
    for track in list(armature.animation_data.nla_tracks):
        armature.animation_data.nla_tracks.remove(track)
    for clip in job["clips"]:
        action = bpy.data.actions[clip["name"]]
        armature.animation_data.action = action
        armature.animation_data.action_slot = action.slots[0]
        folder = Path(job["output_dir"]) / clip["name"]
        folder.mkdir(parents=True)
        length = int(action.frame_range[1])
        middle, needed = covered(body, range(0, length + 1, 3))
        shots = schedule(length, clip["loop"], job["fps"])
        last_pose = last_picture = None
        for i, (frame, yaw) in enumerate(shots):
            picture = folder / f"{i:05d}.png"
            # The final hold has the same pose and camera. Keep its frame numbers
            # for FFmpeg, but only render that picture once at each angle.
            if not clip["loop"] and last_pose == (frame, yaw):
                shutil.copyfile(last_picture, picture)
                continue
            bpy.context.scene.frame_set(frame)
            aim(camera, middle, needed, yaw)
            bpy.context.scene.render.filepath = str(picture)
            bpy.ops.render.render(write_still=True)
            last_pose, last_picture = (frame, yaw), picture


if __name__ == "__main__":
    main()
