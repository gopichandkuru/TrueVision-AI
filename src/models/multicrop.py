from __future__ import annotations

from typing import Sequence
import torch
from PIL import Image
from torchvision import transforms


def extract_multicrop_views(image: Image.Image, image_size: int = 224) -> list[Image.Image]:
    """Return global resized view plus 5 native-resolution patches for large images."""
    rgb = image.convert("RGB")
    w, h = rgb.size
    views: list[Image.Image] = [rgb]

    if min(w, h) >= image_size * 2:
        cx, cy = (w - image_size) // 2, (h - image_size) // 2
        boxes = [
            (cx, cy, cx + image_size, cy + image_size),                 # center
            (0, 0, image_size, image_size),                             # top-left
            (w - image_size, 0, w, image_size),                         # top-right
            (0, h - image_size, image_size, h),                         # bottom-left
            (w - image_size, h - image_size, w, h),                     # bottom-right
        ]
        for box in boxes:
            views.append(rgb.crop(box))
    return views


@torch.no_grad()
def predict_multicrop_ai_prob(
    model: torch.nn.Module,
    image: Image.Image,
    eval_transform: transforms.Compose,
    device: torch.device,
    image_size: int = 224,
    global_weight: float = 0.5,
) -> float:
    """Compute weighted AI probability across global view and native-resolution patches."""
    views = extract_multicrop_views(image, image_size=image_size)
    batch = torch.stack([eval_transform(v) for v in views], dim=0).to(device)
    probs_ai = torch.softmax(model(batch), dim=-1)[:, 1].detach().cpu().tolist()

    if len(probs_ai) == 1:
        return float(probs_ai[0])

    global_prob = float(probs_ai[0])
    patch_mean = float(sum(probs_ai[1:]) / len(probs_ai[1:]))
    return global_weight * global_prob + (1.0 - global_weight) * patch_mean
