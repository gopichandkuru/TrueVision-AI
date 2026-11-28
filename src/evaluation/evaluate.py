from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import torch
import torch.nn.functional as F

from src.data.dataset import LABEL_TO_INDEX
from src.evaluation.metrics import (
    apply_robustness_transform,
    compute_classification_metrics,
    compute_robustness_delta,
)
from src.inference.predict import load_model_from_checkpoint
from src.preprocessing.transforms import build_eval_transforms, load_rgb_image


@torch.no_grad()
def evaluate_manifest_split(
    manifest_csv: Path,
    checkpoint_path: Path,
    split: str = "test",
    threshold: float = 0.50,
    output_json: Path | None = None,
) -> Dict[str, Any]:
    model, ckpt, device = load_model_from_checkpoint(checkpoint_path=checkpoint_path)
    cfg = ckpt.get("config", {})
    image_size = int(cfg.get("image_size", 224))
    tfm = build_eval_transforms(image_size=image_size)

    df = pd.read_csv(manifest_csv)
    sub = df[df["split"] == split].reset_index(drop=True)
    if sub.empty:
        raise ValueError(f"No rows found for split='{split}' in {manifest_csv}")

    targets: List[int] = []
    probs_ai: List[float] = []
    rows_out: List[Dict[str, Any]] = []

    for _, row in sub.iterrows():
        label_str = str(row["label"]).strip().lower()
        if label_str not in LABEL_TO_INDEX:
            continue
        target = LABEL_TO_INDEX[label_str]
        img = load_rgb_image(str(row["path_or_source_id"]))
        tensor = tfm(img).unsqueeze(0).to(device)
        prob_vec = F.softmax(model(tensor), dim=-1).squeeze(0).cpu()
        p_ai = float(prob_vec[1].item())

        targets.append(target)
        probs_ai.append(p_ai)
        rows_out.append(
            {
                "image_id": str(row["image_id"]),
                "target": target,
                "prob_ai": p_ai,
                "pred": int(p_ai >= threshold),
                "generator_family": str(row.get("generator_family", "")),
                "real_source_or_camera": str(row.get("real_source_or_camera", "")),
            }
        )

    overall_metrics = compute_classification_metrics(targets=targets, probs_ai=probs_ai, threshold=threshold)
    base_f1 = float(overall_metrics["f1_ai"] or 0.0)

    robustness_suite = [
        ("jpeg", 75),
        ("jpeg", 50),
        ("resize", 0.5),
        ("crop", 0.8),
        ("blur", 1.5),
    ]
    robustness_results: Dict[str, Any] = {}

    for t_name, t_param in robustness_suite:
        t_probs: List[float] = []
        for _, row in sub.iterrows():
            label_str = str(row["label"]).strip().lower()
            if label_str not in LABEL_TO_INDEX:
                continue
            img = load_rgb_image(str(row["path_or_source_id"]))
            aug_img = apply_robustness_transform(img, t_name, t_param)
            tensor = tfm(aug_img).unsqueeze(0).to(device)
            p_ai = float(F.softmax(model(tensor), dim=-1).squeeze(0)[1].item())
            t_probs.append(p_ai)

        t_metrics = compute_classification_metrics(targets=targets, probs_ai=t_probs, threshold=threshold)
        t_f1 = float(t_metrics["f1_ai"] or 0.0)
        key = f"{t_name}_{t_param}"
        robustness_results[key] = {
            **t_metrics,
            "f1_delta_vs_clean": compute_robustness_delta(base_f1, t_f1),
        }

    report = {
        "split": split,
        "checkpoint_path": str(checkpoint_path),
        "overall": overall_metrics,
        "robustness": robustness_results,
        "predictions": rows_out,
    }

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate checkpoint and robustness suite.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--threshold", type=float, default=0.50)
    parser.add_argument("--output-json", type=Path, default=Path("runs/eval_report.json"))
    args = parser.parse_args()

    report = evaluate_manifest_split(
        manifest_csv=args.manifest,
        checkpoint_path=args.checkpoint,
        split=args.split,
        threshold=args.threshold,
        output_json=args.output_json,
    )
    print(json.dumps({"split": report["split"], "overall": report["overall"], "robustness": report["robustness"]}, indent=2))


if __name__ == "__main__":
    main()
