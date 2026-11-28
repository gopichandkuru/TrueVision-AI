from pathlib import Path

from PIL import Image

from src.data.registry import build_registry
from src.training.train import train_model


def _make_sample(path: Path, rgb) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), color=rgb).save(path, format="PNG")


def test_train_loop_saves_checkpoint(tmp_path: Path) -> None:
    items = [
        (tmp_path / "r1.png", "real", "g1", (20, 30, 40)),
        (tmp_path / "r2.png", "real", "g2", (30, 40, 50)),
        (tmp_path / "r3.png", "real", "g3", (40, 50, 60)),
        (tmp_path / "r4.png", "real", "g4", (50, 60, 70)),
        (tmp_path / "a1.png", "ai_generated", "g5", (180, 40, 40)),
        (tmp_path / "a2.png", "ai_generated", "g6", (190, 50, 50)),
        (tmp_path / "a3.png", "ai_generated", "g7", (200, 60, 60)),
        (tmp_path / "a4.png", "ai_generated", "g8", (210, 70, 70)),
    ]
    records = []
    for path, label, grp, rgb in items:
        _make_sample(path, rgb)
        records.append({"path_or_source_id": str(path), "label": label, "group_key": grp})

    manifest_csv = tmp_path / "manifest.csv"
    df = build_registry(records=records, output_csv=manifest_csv, seed=42)

    # Ensure both train and val have at least 1 sample for deterministic smoke check
    splits = ["train", "val", "test"]
    for idx in df.index:
        df.loc[idx, "split"] = splits[idx % 3]
    df.to_csv(manifest_csv, index=False)

    cfg = {
        "seed": 42,
        "model_name": "resnet50",
        "num_classes": 2,
        "image_size": 224,
        "batch_size": 2,
        "grad_accum_steps": 1,
        "epochs": 1,
        "learning_rate_head": 1e-3,
        "learning_rate_backbone": 1e-4,
        "weight_decay": 1e-4,
        "warmup_epochs": 0,
        "mixed_precision": False,
        "early_stopping_patience": 1,
    }
    out_dir = tmp_path / "run_out"
    summary = train_model(cfg=cfg, manifest_csv=manifest_csv, output_dir=out_dir, pretrained=False)

    assert Path(summary["checkpoint_path"]).exists()
    assert (out_dir / "training_summary.json").exists()
