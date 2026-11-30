from __future__ import annotations

import io
import random
from pathlib import Path
from typing import Union

from PIL import Image, ImageOps
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class RandomJPEGCompression:
    """Simulate social-media / WhatsApp recompression during training."""

    def __init__(self, min_quality: int = 45, max_quality: int = 95, p: float = 0.5) -> None:
        self.min_quality = min_quality
        self.max_quality = max_quality
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        quality = random.randint(self.min_quality, self.max_quality)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        return Image.open(buf).convert("RGB")


def load_rgb_image(image_path: Union[str, Path]) -> Image.Image:
    """Open image safely, apply EXIF orientation, and convert to RGB."""
    path = Path(image_path)
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        return img.convert("RGB")


def build_train_transforms(
    image_size: int = 224,
    augmentation_mode: str = "none",
) -> transforms.Compose:
    """Build deterministic or lightly augmented training transforms."""
    mode = (augmentation_mode or "none").strip().lower()
    if mode not in {"none", "mild_crop_resize", "camera_robust"}:
        raise ValueError(f"Unsupported augmentation_mode: {augmentation_mode!r}")
    ops = []
    if mode == "mild_crop_resize":
        ops.extend(
            [
                transforms.RandomResizedCrop(
                    size=image_size,
                    scale=(0.80, 1.0),
                    ratio=(0.90, 1.10),
                ),
                transforms.RandomHorizontalFlip(p=0.5),
            ]
        )
    elif mode == "camera_robust":
        ops.extend(
            [
                transforms.RandomResizedCrop(
                    size=image_size,
                    scale=(0.75, 1.0),
                    ratio=(0.85, 1.15),
                ),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.12),
                transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.3, 1.2))], p=0.35),
                RandomJPEGCompression(min_quality=45, max_quality=95, p=0.6),
            ]
        )
    else:
        resize_dim = int(round(image_size * 256 / 224))
        ops.extend(
            [
                transforms.Resize(resize_dim),
                transforms.CenterCrop(image_size),
            ]
        )

    ops.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return transforms.Compose(ops)


def build_eval_transforms(image_size: int = 224) -> transforms.Compose:
    """Deterministic validation/test/inference transforms."""
    resize_dim = int(round(image_size * 256 / 224))
    return transforms.Compose(
        [
            transforms.Resize(resize_dim),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

def preprocess_image_tensor(
    image_path: Union[str, Path],
    image_size: int = 224,
    is_train: bool = False,
    augmentation_mode: str = "none",
):
    """Load RGB image with EXIF orientation and return normalized tensor."""
    img = load_rgb_image(image_path)
    tfm = (
        build_train_transforms(image_size=image_size, augmentation_mode=augmentation_mode)
        if is_train
        else build_eval_transforms(image_size=image_size)
    )
    return tfm(img)
