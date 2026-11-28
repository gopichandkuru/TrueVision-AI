from __future__ import annotations

from typing import Optional

from PIL import Image, ImageOps
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_rgb_image(image_path: str) -> Image.Image:
    """Load an image, apply EXIF orientation if present, and return RGB PIL Image."""
    with Image.open(image_path) as img:
        oriented = ImageOps.exif_transpose(img)
        return oriented.convert("RGB")


def build_eval_transforms(image_size: int = 224) -> transforms.Compose:
    """Deterministic preprocessing for validation, test, and inference."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def build_train_transforms(
    image_size: int = 224,
    augmentation_mode: str = "none",
) -> transforms.Compose:
    """Controlled training transforms for ablations ('none' or 'mild_crop_resize')."""
    mode = augmentation_mode.strip().lower()
    if mode == "none":
        ops = [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    elif mode == "mild_crop_resize":
        ops = [
            transforms.RandomResizedCrop(
                size=image_size,
                scale=(0.8, 1.0),
                ratio=(0.9, 1.1),
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    else:
        raise ValueError(f"Unsupported augmentation_mode: {augmentation_mode}")

    return transforms.Compose(ops)


def preprocess_image_tensor(
    image_path: str,
    image_size: int = 224,
    is_train: bool = False,
    augmentation_mode: str = "none",
    transform: Optional[transforms.Compose] = None,
):
    """Load RGB image and return normalized tensor of shape (3, H, W)."""
    img = load_rgb_image(image_path)
    tfm = transform or (
        build_train_transforms(image_size=image_size, augmentation_mode=augmentation_mode)
        if is_train
        else build_eval_transforms(image_size=image_size)
    )
    return tfm(img)
