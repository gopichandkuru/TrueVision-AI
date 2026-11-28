from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterator

from src.data.registry import VALID_LABELS, build_registry

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def iter_folder_records(
    root_dir: Path,
    source_dataset: str = "pilot",
    license_str: str = "",
) -> Iterator[dict]:
    """Expects <root_dir>/<label>/[<generator_or_camera>/]<image_files>."""
    for path in sorted(root_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS:
            continue
        rel_parts = path.relative_to(root_dir).parts
        label = rel_parts[0].lower() if len(rel_parts) >= 2 else "unknown"
        if label not in VALID_LABELS:
            label = "unknown"
        sub_tag = rel_parts[1] if len(rel_parts) >= 3 else ""
        generator_family = sub_tag if label == "ai_generated" else ""
        real_camera = sub_tag if label == "real" else ""

        yield {
            "path_or_source_id": str(path),
            "label": label,
            "source_dataset": source_dataset,
            "generator_family": generator_family,
            "real_source_or_camera": real_camera,
            "license": license_str,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build TrueVision-AI dataset registry manifest.")
    parser.add_argument("--input-dir", type=Path, required=True, help="Root directory of pilot/dataset images")
    parser.add_argument("--output-csv", type=Path, default=Path("data/manifests/pilot_registry.csv"))
    parser.add_argument("--source-dataset", type=str, default="pilot")
    parser.add_argument("--license", type=str, default="")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = build_registry(
        records=iter_folder_records(args.input_dir, args.source_dataset, args.license),
        output_csv=args.output_csv,
        seed=args.seed,
    )
    print(f"Wrote {len(df)} rows to {args.output_csv}")
    print(df["split"].value_counts(dropna=False))


if __name__ == "__main__":
    main()
