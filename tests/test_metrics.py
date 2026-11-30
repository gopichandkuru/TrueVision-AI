from PIL import Image

from src.evaluation.metrics import (
    apply_robustness_transform,
    compute_classification_metrics,
    compute_robustness_delta,
)


def test_metrics_and_robustness_transforms() -> None:
    targets = [0, 0, 1, 1]
    probs = [0.1, 0.6, 0.6, 0.9]
    m = compute_classification_metrics(targets, probs, threshold=0.5)

    assert m["accuracy"] == 0.75
    assert m["fp"] == 1
    assert m["false_positive_rate_real"] == 0.5
    assert round(m["roc_auc"], 4) == 0.875

    img = Image.new("RGB", (128, 128), color=(90, 140, 200))
    for mode, param in [("jpeg", 65), ("resize", 0.5), ("crop", 0.75), ("blur", 1.2)]:
        out = apply_robustness_transform(img, mode, param)
        assert out.size == (128, 128)
        assert out.mode == "RGB"

    assert round(compute_robustness_delta(0.90, 0.82), 4) == -0.08
