from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import imagehash
import pandas as pd
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import GroupShuffleSplit

REGISTRY_COLUMNS = [
    "image_id",
    "file_hash",
    "path_or_source_id",
    "label",
    "source_dataset",
    "generator_family",
    "generator_version",
    "prompt_id",
    "real_source_or_camera",
    "resolution",
    "file_format",
    "split",
    "license",
    "duplicate_group",
    "collection_date",
    "notes",
]

VALID_LABELS = {"real", "ai_generated", "unknown", "manipulated"}


def compute_sha256(file_path: Path) -> str:
    h = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_image(file_path: Path) -> tuple[bool, str, str, str]:
    """Return (is_valid, resolution_str, fmt, phash_str)."""
    try:
        with Image.open(file_path) as img:
            img.verify()
        with Image.open(file_path) as img:
            w, h = img.size
            fmt = img.format or file_path.suffix.lstrip(".").upper() or "UNKNOWN"
            rgb = img.convert("RGB")
            ph = str(imagehash.phash(rgb))
        return True, f"{w}x{h}", fmt, ph
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return False, "invalid", "CORRUPT", f"err:{type(exc).__name__}"


def build_registry(
    records: Iterable[dict],
    output_csv: Path,
    seed: int = 42,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> pd.DataFrame:
    assert abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-6, "Split ratios must sum to 1.0"

    rows = []
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    for idx, item in enumerate(records):
        src_path = Path(item["path_or_source_id"])
        label = str(item["label"]).strip().lower()
        if label not in VALID_LABELS:
            raise ValueError(f"Invalid label '{label}' for {src_path}")

        valid, resolution, fmt, phash_val = inspect_image(src_path)
        sha256_val = compute_sha256(src_path) if src_path.exists() else "missing"
        source_tag = item.get("generator_family") or item.get("real_source_or_camera") or "src"
        group_key = item.get("group_key") or f"{label}_{source_tag}_{phash_val[:8]}"

        rows.append(
            {
                "image_id": item.get("image_id") or f"img_{idx:06d}_{sha256_val[:10]}",
                "file_hash": sha256_val,
                "path_or_source_id": str(src_path),
                "label": label,
                "source_dataset": item.get("source_dataset", ""),
                "generator_family": item.get("generator_family", ""),
                "generator_version": item.get("generator_version", ""),
                "prompt_id": item.get("prompt_id", ""),
                "real_source_or_camera": item.get("real_source_or_camera", ""),
                "resolution": resolution,
                "file_format": fmt,
                "split": "unassigned",
                "license": item.get("license", ""),
                "duplicate_group": phash_val,
                "collection_date": item.get("collection_date", now_iso),
                "notes": item.get("notes", "" if valid else "corrupt_or_unreadable_image"),
                "_valid": valid,
                "_group_key": group_key,
            }
        )

    df = pd.DataFrame(rows)
    # Deduplicate exact file hashes while keeping first occurrence
    df = df.drop_duplicates(subset=["file_hash"], keep="first").reset_index(drop=True)

    valid_mask = df["_valid"] & (df["label"] != "unknown")
    valid_df = df[valid_mask].copy()

    if len(valid_df) >= 3 and valid_df["_group_key"].nunique() >= 3:
        gss_test = GroupShuffleSplit(n_splits=1, test_size=test_ratio, random_state=seed)
        train_val_idx, test_idx = next(gss_test.split(valid_df, groups=valid_df["_group_key"]))

        train_val_df = valid_df.iloc[train_val_idx]
        rel_val_size = val_ratio / (train_ratio + val_ratio)
        gss_val = GroupShuffleSplit(n_splits=1, test_size=rel_val_size, random_state=seed)
        train_rel_idx, val_rel_idx = next(
            gss_val.split(train_val_df, groups=train_val_df["_group_key"])
        )

        train_idx = train_val_df.iloc[train_rel_idx].index
        val_idx = train_val_df.iloc[val_rel_idx].index
        test_final_idx = valid_df.iloc[test_idx].index

        df.loc[train_idx, "split"] = "train"
        df.loc[val_idx, "split"] = "val"
        df.loc[test_final_idx, "split"] = "test"
    else:
        df.loc[valid_df.index, "split"] = "pilot_unsplit"

    df.loc[df["label"] == "unknown", "split"] = "unknown_excluded"

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df = df[REGISTRY_COLUMNS]
    out_df.to_csv(output_csv, index=False)

    manifest_hash = hashlib.sha256(output_csv.read_bytes()).hexdigest()
    meta_path = output_csv.with_suffix(".manifest_hash.json")
    meta_path.write_text(
        json.dumps(
            {
                "manifest_file": str(output_csv),
                "sha256": manifest_hash,
                "total_rows": int(len(out_df)),
                "split_counts": out_df["split"].value_counts().to_dict(),
            },
            indent=2,
        )
    )
    return out_df
