from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn.functional as F

from src.models.classifier import TrueVisionClassifier
from src.preprocessing.transforms import build_eval_transforms, load_rgb_image

INDEX_TO_LABEL = {
    0: "real",
    1: "ai_generated",
}


def load_model_from_checkpoint(
    checkpoint_path: Path,
    device: Optional[torch.device] = None,
    pretrained_backbone: bool = False,
) -> tuple[TrueVisionClassifier, Dict[str, Any], torch.device]:
    target_device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        ckpt = torch.load(checkpoint_path, map_location=target_device, weights_only=True)
    except Exception:
        ckpt = torch.load(checkpoint_path, map_location=target_device, weights_only=False)
    cfg = ckpt.get("config", {}) if isinstance(ckpt, dict) else {}

    model = TrueVisionClassifier(
        model_name=str(cfg.get("model_name", "resnet50")),
        num_classes=int(cfg.get("num_classes", 2)),
        pretrained=pretrained_backbone,
        freeze_backbone=False,
    ).to(target_device)

    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.eval()
    return model, ckpt if isinstance(ckpt, dict) else {}, target_device


@torch.no_grad()
def predict_image(
    image_path: Path,
    checkpoint_path: Path,
    threshold: float = 0.50,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    model, ckpt, target_device = load_model_from_checkpoint(
        checkpoint_path=checkpoint_path,
        device=device,
        pretrained_backbone=False,
    )
    cfg = ckpt.get("config", {})
    image_size = int(cfg.get("image_size", 224))

    rgb = load_rgb_image(str(image_path))
    tfm = build_eval_transforms(image_size=image_size)
    tensor = tfm(rgb).unsqueeze(0).to(target_device)

    logits = model(tensor)
    probs = F.softmax(logits, dim=-1).squeeze(0).cpu()
    prob_real = float(probs[0].item())
    prob_ai = float(probs[1].item())

    pred_idx = 1 if prob_ai >= threshold else 0
    predicted_class = INDEX_TO_LABEL[pred_idx]
    confidence = prob_ai if pred_idx == 1 else prob_real

    return {
        "image_path": str(image_path),
        "predicted_class": predicted_class,
        "ai_probability": prob_ai,
        "real_probability": prob_real,
        "confidence": float(confidence),
        "threshold": float(threshold),
        "model_name": str(cfg.get("model_name", model.model_name)),
        "checkpoint_epoch": ckpt.get("epoch"),
    }
