from pathlib import Path
from typing import Tuple

import pytest
from PIL import Image

from src.preprocessing.transforms import (
    build_eval_transforms,
    build_train_transforms,
    preprocess_image_tensor,
)


def _save_test_image(path: Path, size: Tuple[int, int] = (160, 120)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("L", size, color=128).save(path, format="PNG")


def test_eval_and_train_transform_shapes(tmp_path: Path) -> None:
    img_path = tmp_path / "sample.png"
    _save_test_image(img_path)

    eval_t = preprocess_image_tensor(str(img_path), image_size=224, is_train=False)
    assert tuple(eval_t.shape) == (3, 224, 224)

    train_t = preprocess_image_tensor(
        str(img_path), image_size=224, is_train=True, augmentation_mode="mild_crop_resize"
    )
    assert tuple(train_t.shape) == (3, 224, 224)

    assert isinstance(build_eval_transforms(224), object)
    assert isinstance(build_train_transforms(224, "none"), object)


def test_invalid_augmentation_mode_raises() -> None:
    with pytest.raises(ValueError):
        build_train_transforms(224, "heavy_unknown_mode")
