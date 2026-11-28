from pathlib import Path

import torch
from PIL import Image

from src.inference.predict import predict_image
from src.models.classifier import TrueVisionClassifier


def test_predict_image_schema(tmp_path: Path) -> None:
    img_path = tmp_path / "test_sample.png"
    Image.new("RGB", (80, 80), color=(120, 150, 180)).save(img_path, format="PNG")

    model = TrueVisionClassifier(model_name="resnet50", num_classes=2, pretrained=False)
    ckpt_path = tmp_path / "model.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": {"model_name": "resnet50", "num_classes": 2, "image_size": 224},
            "epoch": 1,
        },
        ckpt_path,
    )

    result = predict_image(image_path=img_path, checkpoint_path=ckpt_path, threshold=0.5)
    assert result["predicted_class"] in ("real", "ai_generated")
    assert abs((result["ai_probability"] + result["real_probability"]) - 1.0) < 1e-5
    assert 0.0 <= result["confidence"] <= 1.0
    assert result["model_name"] == "resnet50"
