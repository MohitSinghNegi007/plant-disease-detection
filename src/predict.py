"""Predict the disease in a single leaf photo.

    python -m src.predict path/to/leaf.jpg
    python -m src.predict path/to/leaf.jpg --gradcam reports/gradcam.png
"""
import argparse
from pathlib import Path

import torch
from PIL import Image

from . import config
from .data import eval_transform, resize_crop
from .gradcam import GradCAM, overlay
from .model import get_device, load_checkpoint, pretty_name


class Predictor:
    def __init__(self, checkpoint=config.CHECKPOINT, device=None):
        self.device = device or get_device()
        self.model, self.class_names = load_checkpoint(checkpoint, self.device)
        self.transform = eval_transform()
        self.cam = GradCAM(self.model, self.model.features[-1])

    def _tensor(self, img):
        return self.transform(img.convert("RGB")).unsqueeze(0).to(self.device)

    @torch.no_grad()
    def predict(self, img, top_k=3):
        probs = self.model(self._tensor(img)).softmax(1)[0]
        top = probs.topk(top_k)
        return [(self.class_names[i], p) for p, i in zip(top.values.tolist(), top.indices.tolist())]

    def explain(self, img):
        """Grad-CAM heatmap over the (resized, cropped) image the model actually saw."""
        cam, _ = self.cam(self._tensor(img))
        return overlay(resize_crop()(img.convert("RGB")), cam)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("image", type=Path)
    p.add_argument("--checkpoint", type=Path, default=config.CHECKPOINT)
    p.add_argument("--gradcam", type=Path, help="save a Grad-CAM overlay to this path")
    args = p.parse_args()

    predictor = Predictor(args.checkpoint)
    img = Image.open(args.image)
    for name, prob in predictor.predict(img):
        print(f"{prob:7.2%}  {pretty_name(name)}")
    if args.gradcam:
        predictor.explain(img).save(args.gradcam)
        print(f"Grad-CAM saved to {args.gradcam}")


if __name__ == "__main__":
    main()
