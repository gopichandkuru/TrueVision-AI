import json
from pathlib import Path

import torch
from PIL import Image

from src.data.registry import build_registry
from src.evaluation.evaluate import evaluate_manifest_split
from src.models.classifier import TrueVisionClassifier


def _write_rgb(path: Path, rgb) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), color=rgb).save(path, format="PNG")


def test_evaluate_manifest_split_generates_report(tmp_path: Path) -> None:
    items = [
        (tmp_path / "r1.png", "real", "g1", (15, 25, 35)),
        (tmp_path / "r2.png", "real", "g2", (25, 35, 45)),
        (tmp_path / "r3.png", "real", "g3", (35, 45, 55)),
        (tmp_path / "a1.png", "ai_generated", "g4", (180, 30, 30)),
        (tmp_path / "a2.png", "ai_generated", "g5", (190, 40, 40)),
        (tmp_path / "a3.png", "ai_generated", "g6", (200, 50, 50)),
    ]
    records = []
    for p, label, grp, rgb in items:
        _write_rgb(p, rgb)
        records.append({"path_or_source_id": str(p), "label": label, "group_key": grp})

    manifest_csv = tmp_path / "manifest.csv"
    df = build_registry(records=records, output_csv=manifest_csv, seed=42)
    df.loc[:, "split"] = "test"
    df.to_csv(manifest_csv, index=False)

    model = TrueVisionClassifier(model_name="resnet50", num_classes=2, pretrained=False)
    ckpt_path = tmp_path / "best.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": {"model_name": "resnet50", "num_classes": 2, "image_size": 224},
            "epoch": 1,
        },
        ckpt_path,
    )

    out_json = tmp_path / "eval_report.json"
    report = evaluate_manifest_split(
        manifest_csv=manifest_csv,
        checkpoint_path=ckpt_path,
        split="test",
        threshold=0.5,
        output_json=out_json,
    )

    assert out_json.exists()
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["overall"]["n_samples"] == 6
    assert "jpeg_75" in loaded["robustness"]
    assert "f1_delta_vs_clean" in loaded["robustness"]["jpeg_75"]
    assert len(report["predictions"]) == 6
