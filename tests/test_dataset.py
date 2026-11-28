from pathlib import Path

from PIL import Image

from src.data.dataset import TrueVisionDataset, create_dataloader
from src.data.registry import build_registry


def _write_png(path: Path, rgb) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (96, 96), color=rgb).save(path, format="PNG")


def test_dataset_and_dataloader_shapes(tmp_path: Path) -> None:
    samples = [
        (tmp_path / "r1.png", "real", "g1", (10, 20, 30)),
        (tmp_path / "r2.png", "real", "g2", (40, 50, 60)),
        (tmp_path / "r3.png", "real", "g3", (70, 80, 90)),
        (tmp_path / "a1.png", "ai_generated", "g4", (150, 20, 40)),
        (tmp_path / "a2.png", "ai_generated", "g5", (200, 60, 80)),
        (tmp_path / "a3.png", "ai_generated", "g6", (240, 100, 120)),
    ]
    records = []
    for p, label, grp, color in samples:
        _write_png(p, color)
        records.append(
            {
                "path_or_source_id": str(p),
                "label": label,
                "group_key": grp,
            }
        )

    manifest_csv = tmp_path / "manifest.csv"
    df = build_registry(records=records, output_csv=manifest_csv, seed=42)
    active_splits = tuple(sorted(s for s in df["split"].unique() if s in {"train", "val", "test"}))
    assert len(active_splits) >= 1

    ds = TrueVisionDataset(manifest_csv=manifest_csv, splits=active_splits)
    tensor, target, image_id = ds[0]
    assert tuple(tensor.shape) == (3, 224, 224)
    assert target in (0, 1)
    assert isinstance(image_id, str) and len(image_id) > 0

    loader = create_dataloader(
        manifest_csv=manifest_csv,
        split=active_splits[0],
        batch_size=2,
        image_size=224,
        is_train=False,
        num_workers=0,
    )
    batch_x, batch_y, batch_ids = next(iter(loader))
    assert batch_x.ndim == 4 and batch_x.shape[1:] == (3, 224, 224)
    assert len(batch_y) == len(batch_ids)
