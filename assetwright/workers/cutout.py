"""Cut the subject out of an image with BiRefNet (MIT). Runs in the rig environment.

usage: cutout.py <birefnet dir> <input image> <output RGBA png>
"""

import sys

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from transformers import AutoModelForImageSegmentation


def main(model_dir: str, source: str, target: str) -> None:
    model = AutoModelForImageSegmentation.from_pretrained(
        model_dir, trust_remote_code=True, local_files_only=True)
    model.to("cuda").eval().half()
    image = Image.open(source).convert("RGB")
    prepare = transforms.Compose([
        transforms.Resize((1024, 1024)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    with torch.no_grad():
        mask = model(prepare(image).unsqueeze(0).to("cuda").half())[-1].sigmoid()[0, 0]
    alpha = Image.fromarray((mask.float().cpu().numpy() * 255).astype(np.uint8)).resize(
        image.size, Image.Resampling.LANCZOS)
    coverage = float((np.asarray(alpha) > 200).mean())
    print(f"subject covers {coverage:.1%} of the image")
    if not 0.01 < coverage < 0.95:
        raise SystemExit("no clear subject found in the image")
    image.putalpha(alpha)
    image.save(target)


if __name__ == "__main__":
    main(*sys.argv[1:4])
