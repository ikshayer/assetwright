"""The ComfyUI graphs: Z-Image (text to image), TRELLIS.2 (image to textured mesh), Stable Audio (text to sound)."""

from __future__ import annotations

from dataclasses import dataclass

TRELLIS_NODES = ("ComfyUI-GGUF", "ComfyUI-Trellis2-GGUF")


def image_graph(prompt: str, *, seed: int, width: int, height: int, steps: int = 25) -> dict[str, dict]:
    return {
        "unet": {"class_type": "UNETLoader", "inputs": {
            "unet_name": "z_image_int8_convrot.safetensors", "weight_dtype": "default"}},
        "clip": {"class_type": "CLIPLoader", "inputs": {
            "clip_name": "qwen_3_4b.safetensors", "type": "lumina2", "device": "default"}},
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": "ae.safetensors"}},
        "positive": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["clip", 0]}},
        "negative": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["clip", 0]}},
        "shift": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["unet", 0], "shift": 3.0}},
        "latent": {"class_type": "EmptySD3LatentImage", "inputs": {
            "width": width, "height": height, "batch_size": 1}},
        "sample": {"class_type": "KSampler", "inputs": {
            "model": ["shift", 0], "positive": ["positive", 0], "negative": ["negative", 0],
            "latent_image": ["latent", 0], "seed": seed, "steps": steps, "cfg": 4.0,
            "sampler_name": "res_multistep", "scheduler": "simple", "denoise": 1.0}},
        "decode": {"class_type": "VAEDecodeTiled", "inputs": {
            "samples": ["sample", 0], "vae": ["vae", 0], "tile_size": 512, "overlap": 64,
            "temporal_size": 64, "temporal_overlap": 8}},
        "save": {"class_type": "SaveImage", "inputs": {
            "images": ["decode", 0], "filename_prefix": "image"}},
    }


@dataclass(frozen=True)
class MeshDetail:
    pipeline: str
    faces: int
    texture: int
    contouring: str


# The face count is set at generation: decimating a finished TRELLIS mesh wrecks its UVs.
MESH_DETAIL = {
    "low": MeshDetail("512", 10_000, 512, "512"),
    "medium": MeshDetail("1024_cascade", 25_000, 1024, "1024"),
    "high": MeshDetail("1024_cascade", 100_000, 2048, "1024"),
}


def mesh_graph(cutout_name: str, *, detail: MeshDetail, seed: int) -> dict[str, dict]:
    """`cutout_name` must be RGBA with the background already removed.

    The node's own background removal stays off: it would load BRIA RMBG, which is licensed for
    non-commercial use only.
    """
    return {
        "image": {"class_type": "Trellis2LoadImageWithTransparency_GGUF",
                  "inputs": {"image": cutout_name}},
        "crop": {"class_type": "Trellis2PreProcessImage_GGUF", "inputs": {
            "image": ["image", 2], "padding": 0, "remove_background": False}},
        "model": {"class_type": "Trellis2LoadModel_GGUF", "inputs": {
            "modelname": "TRELLIS.2-4B", "model_format": "GGUF Q8_0", "backend": "flash_attn",
            "device": "cuda", "low_vram": True, "keep_models_loaded": False}},
        "generate": {"class_type": "Trellis2MeshWithVoxelGenerator_GGUF", "inputs": {
            "pipeline": ["model", 0], "image": ["crop", 0], "seed": seed,
            "pipeline_type": detail.pipeline, "sparse_structure_steps": 12, "shape_steps": 12,
            "texture_steps": 12, "max_num_tokens": 49_152, "sparse_structure_resolution": 32,
            "max_views": 4, "generate_texture_slat": True, "use_tiled_decoder": True}},
        "finish": {"class_type": "Trellis2PostProcessAndUnWrapAndRasterizer_GGUF", "inputs": {
            "mesh": ["generate", 0], "bvh": ["generate", 1],
            "mesh_cluster_threshold_cone_half_angle_rad": 60.0,
            "mesh_cluster_refine_iterations": 0, "mesh_cluster_global_iterations": 1,
            "mesh_cluster_smooth_strength": 1, "texture_size": detail.texture,
            "remesh": True, "remesh_band": 1.0, "remesh_project": 0.0,
            "target_face_num": detail.faces, "simplify_method": "Cumesh", "fill_holes": True,
            "texture_alpha_mode": "OPAQUE", "dual_contouring_resolution": detail.contouring,
            "double_side_material": False, "remove_floaters": True, "bake_on_vertices": False,
            "use_custom_normals": False, "uv_unwrap_method": "Xatlas", "remove_inner_faces": True}},
        "export": {"class_type": "Trellis2ExportMesh_GGUF", "inputs": {
            "trimesh": ["finish", 0], "filename_prefix": "mesh", "file_format": "glb"}},
    }


def sound_graph(prompt: str, *, seconds: float, seeds: list[int]) -> dict[str, dict]:
    """One take per seed, saved in that order. The settings are the ones this distilled model is made for."""
    graph: dict[str, dict] = {
        "model": {"class_type": "CheckpointLoaderSimple", "inputs": {
            "ckpt_name": "stable_audio_3_medium.safetensors"}},
        "clip": {"class_type": "CLIPLoader", "inputs": {
            "clip_name": "t5gemma_b_b_ul2.safetensors", "type": "stable_audio", "device": "default"}},
        "positive": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["clip", 0]}},
        "negative": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["clip", 0]}},
        "latent": {"class_type": "EmptyLatentAudio", "inputs": {"seconds": seconds, "batch_size": 1}},
    }
    for take, seed in enumerate(seeds, start=1):
        graph[f"sample{take}"] = {"class_type": "KSampler", "inputs": {
            "model": ["model", 0], "positive": ["positive", 0], "negative": ["negative", 0],
            "latent_image": ["latent", 0], "seed": seed, "steps": 8, "cfg": 1.0,
            "sampler_name": "lcm", "scheduler": "simple", "denoise": 1.0}}
        graph[f"decode{take}"] = {"class_type": "VAEDecodeAudio", "inputs": {
            "samples": [f"sample{take}", 0], "vae": ["model", 2]}}
        graph[f"save{take}"] = {"class_type": "SaveAudio", "inputs": {
            "audio": [f"decode{take}", 0], "filename_prefix": f"take{take:02d}"}}
    return graph
