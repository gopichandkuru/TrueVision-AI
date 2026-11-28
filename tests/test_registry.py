import json
from pathlib import Path

from PIL import Image

from src.data.registry import REGISTRY_COLUMNS, build_registry


def _make_img(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), color=color).save(path, format="PNG")


def test_build_registry_dedup_and_manifest(tmp_path: Path) -> None:
    img_a = tmp_path / "real" / "cam1" / "a.png"
    img_a_dup = tmp_path / "real" / "cam1" / "a_copy.png"
    img_b = tmp_path / "ai_generated" / "sd" / "b.png"
    img_c = tmp_path / "real" / "cam2" / "c.png"
    img_d = tmp_path / "ai_generated" / "mj" / "d.png"

    _make_img(img_a, (10, 20, 30))
    _make_img(img_a_dup, (10, 20, 30))
    _make_img(img_b, (200, 100, 50))
    _make_img(img_c, (40, 80, 120))
    _make_img(img_d, (250, 210, 170))

    records = [
        {"path_or_source_id": str(img_a), "label": "real", "real_source_or_camera": "cam1", "group_key": "g1"},
        {"path_or_source_id": str(img_a_dup), "label": "real", "real_source_or_camera": "cam1", "group_key": "g1"},
        {"path_or_source_id": str(img_b), "label": "ai_generated", "generator_family": "sd", "group_key": "g2"},
        {"path_or_source_id": str(img_c), "label": "real", "real_source_or_camera": "cam2", "group_key": "g3"},
        {"path_or_source_id": str(img_d), "label": "ai_generated", "generator_family": "mj", "group_key": "g4"},
    ]

    out_csv = tmp_path / "registry.csv"
    df = build_registry(records=records, output_csv=out_csv, seed=42)

    assert list(df.columns) == REGISTRY_COLUMNS
    # Exact duplicate img_a_dup should be deduplicated to 4 unique rows
    assert len(df) == 4
    meta = json.loads(out_csv.with_suffix(".manifest_hash.json").read_text())
    assert meta["total_rows"] == 4
    assert len(meta["sha256"]) == 64
