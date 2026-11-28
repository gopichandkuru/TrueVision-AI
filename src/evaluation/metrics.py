from __future__ import annotations

import io
from typing import Dict, List, Optional, Sequence

import numpy as np
from PIL import Image, ImageFilter
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_classification_metrics(
    targets: Sequence[int],
    probs_ai: Sequence[float],
    threshold: float = 0.50,
) -> Dict[str, Optional[float]]:
    y_true = np.asarray(targets, dtype=np.int64)
    y_prob = np.asarray(probs_ai, dtype=np.float64)
    y_pred = (y_prob >= threshold).astype(np.int64)

    metrics: Dict[str, Optional[float]] = {
        "n_samples": int(len(y_true)),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)) if len(y_true) > 0 else None,
        "precision_ai": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)) if len(y_true) > 0 else None,
        "recall_ai": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)) if len(y_true) > 0 else None,
        "f1_ai": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)) if len(y_true) > 0 else None,
        "roc_auc": None,
        "pr_auc": None,
        "false_positive_rate_real": None,
    }

    if len(np.unique(y_true)) == 2:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
        metrics["pr_auc"] = float(average_precision_score(y_true, y_prob))

    real_mask = y_true == 0
    if np.any(real_mask):
        false_positives = np.sum(y_pred[real_mask] == 1)
        metrics["false_positive_rate_real"] = float(false_positives / np.sum(real_mask))

    if len(y_true) > 0:
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        metrics["tn"] = int(cm[0, 0])
        metrics["fp"] = int(cm[0, 1])
        metrics["fn"] = int(cm[1, 0])
        metrics["tp"] = int(cm[1, 1])

    return metrics


def apply_robustness_transform(
    image: Image.Image,
    transform_name: str,
    param: Optional[float] = None,
) -> Image.Image:
    """Apply controlled test-time transformation for robustness evaluation."""
    rgb = image.convert("RGB")
    name = transform_name.strip().lower()

    if name == "original":
        return rgb
    if name == "jpeg":
        quality = int(param if param is not None else 70)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        with Image.open(buf) as resaved:
            return resaved.convert("RGB")
    if name == "resize":
        scale = float(param if param is not None else 0.5)
        w, h = rgb.size
        nw, nh = max(16, int(w * scale)), max(16, int(h * scale))
        down = rgb.resize((nw, nh), Image.BILINEAR)
        return down.resize((w, h), Image.BILINEAR)
    if name == "crop":
        ratio = float(param if param is not None else 0.8)
        w, h = rgb.size
        cw, ch = max(16, int(w * ratio)), max(16, int(h * ratio))
        left = (w - cw) // 2
        top = (h - ch) // 2
        cropped = rgb.crop((left, top, left + cw, top + ch))
        return cropped.resize((w, h), Image.BILINEAR)
    if name == "blur":
        radius = float(param if param is not None else 1.5)
        return rgb.filter(ImageFilter.GaussianBlur(radius=radius))

    raise ValueError(f"Unsupported robustness transform: {transform_name}")


def compute_robustness_delta(
    baseline_f1: float,
    transformed_f1: float,
) -> float:
    """Negative values indicate a performance drop under transformation."""
    return float(transformed_f1 - baseline_f1)
