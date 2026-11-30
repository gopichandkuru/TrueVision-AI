from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import yaml

from src.data.dataset import LABEL_TO_INDEX, create_dataloader
from src.evaluation.metrics import compute_classification_metrics
from src.models.classifier import TrueVisionClassifier
from src.preprocessing.transforms import build_eval_transforms, load_rgb_image


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(config_path: Path) -> Dict:
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_optimizer_and_scheduler(
    model: TrueVisionClassifier,
    cfg: Dict,
    total_steps: int,
) -> Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR]:
    head_params = model._classifier_params()
    backbone_params = [p for p in model.backbone.parameters() if p not in head_params and p.requires_grad]
    trainable_head = [p for p in head_params if p.requires_grad]

    lr_head = float(cfg.get("learning_rate_head", 1e-3))
    lr_backbone = float(cfg.get("learning_rate_backbone", 1e-4))
    weight_decay = float(cfg.get("weight_decay", 1e-4))

    param_groups = []
    if trainable_head:
        param_groups.append({"params": trainable_head, "lr": lr_head, "weight_decay": weight_decay})
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": lr_backbone, "weight_decay": weight_decay})

    optimizer = torch.optim.AdamW(param_groups)

    warmup_epochs = int(cfg.get("warmup_epochs", 1))
    epochs = int(cfg.get("epochs", 10))
    steps_per_epoch = max(1, total_steps // max(1, epochs))
    warmup_steps = warmup_epochs * steps_per_epoch

    def lr_lambda(current_step: int) -> float:
        if warmup_steps > 0 and current_step < warmup_steps:
            return float(current_step + 1) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    return optimizer, scheduler


@torch.no_grad()
def evaluate_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
    threshold: float = 0.50,
) -> Dict[str, Optional[float]]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_probs_ai = []
    all_targets = []

    for batch_x, batch_y, _ in loader:
        batch_x = batch_x.to(device, non_blocking=True)
        batch_y = batch_y.to(device, non_blocking=True)
        logits = model(batch_x)
        loss = criterion(logits, batch_y)

        bs = batch_y.size(0)
        total_loss += float(loss.item()) * bs
        total_samples += bs

        probs_ai = torch.softmax(logits, dim=-1)[:, 1].detach().cpu().numpy()
        all_probs_ai.extend(probs_ai.tolist())
        all_targets.extend(batch_y.cpu().numpy().tolist())

    avg_loss = total_loss / max(1, total_samples)
    cls_metrics = compute_classification_metrics(
        targets=all_targets,
        probs_ai=all_probs_ai,
        threshold=threshold,
    )

    return {
        "loss": avg_loss,
        "accuracy": cls_metrics["accuracy"],
        "val_f1": cls_metrics["f1_ai"],
        "precision_ai": cls_metrics["precision_ai"],
        "recall_ai": cls_metrics["recall_ai"],
        "false_positive_rate_real": cls_metrics["false_positive_rate_real"],
        "roc_auc": cls_metrics["roc_auc"],
    }


@torch.no_grad()
def evaluate_split_with_checkpoint(
    checkpoint_path: Path,
    manifest_csv: Path,
    split: str = "test",
    threshold: float = 0.50,
) -> Optional[Dict]:
    import pandas as pd

    df = pd.read_csv(manifest_csv)
    sub = df[df["split"] == split].reset_index(drop=True)
    if sub.empty:
        return None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {}) if isinstance(ckpt, dict) else {}
    image_size = int(cfg.get("image_size", 224))
    model_name = str(cfg.get("model_name", "resnet50"))
    num_classes = int(cfg.get("num_classes", 2))

    drop_rate = float(cfg.get("drop_rate", 0.3))
    model = TrueVisionClassifier(
        model_name=model_name,
        num_classes=num_classes,
        pretrained=False,
        freeze_backbone=False,
        drop_rate=drop_rate,
    ).to(device)
    raw_sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    state_dict = {(k[7:] if k.startswith("module.") else k): v for k, v in raw_sd.items()}
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    tfm = build_eval_transforms(image_size=image_size)
    targets = []
    probs_ai = []
    for _, row in sub.iterrows():
        label_str = str(row["label"]).strip().lower()
        if label_str not in LABEL_TO_INDEX:
            continue
        img = load_rgb_image(str(row["path_or_source_id"]))
        tensor = tfm(img).unsqueeze(0).to(device)
        p_ai = float(torch.softmax(model(tensor), dim=-1).squeeze(0)[1].item())
        targets.append(LABEL_TO_INDEX[label_str])
        probs_ai.append(p_ai)

    if not targets:
        return None

    return {
        "split": split,
        "checkpoint_path": str(checkpoint_path),
        "metrics": compute_classification_metrics(targets=targets, probs_ai=probs_ai, threshold=threshold),
    }


def train_model(
    cfg: Dict,
    manifest_csv: Path,
    output_dir: Path,
    pretrained: bool = True,
    resume_from: Optional[Path] = None,
) -> Dict:
    seed = int(cfg.get("seed", 42))
    seed_everything(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = int(cfg.get("batch_size", 8))
    grad_accum_steps = max(1, int(cfg.get("grad_accum_steps", 1)))
    image_size = int(cfg.get("image_size", 224))
    epochs = int(cfg.get("epochs", 10))
    patience = int(cfg.get("early_stopping_patience", 3))
    aug_mode = str(cfg.get("augmentation_mode", "none"))
    freeze_backbone = bool(cfg.get("freeze_backbone", False))
    threshold = float(cfg.get("decision_threshold", 0.50))

    train_loader = create_dataloader(
        manifest_csv=manifest_csv,
        split="train",
        batch_size=batch_size,
        image_size=image_size,
        is_train=True,
        augmentation_mode=aug_mode,
        num_workers=0,
    )
    val_loader = create_dataloader(
        manifest_csv=manifest_csv,
        split="val",
        batch_size=batch_size,
        image_size=image_size,
        is_train=False,
        num_workers=0,
    )

    drop_rate = float(cfg.get("drop_rate", 0.3))
    label_smoothing = float(cfg.get("label_smoothing", 0.05))
    model = TrueVisionClassifier(
        model_name=str(cfg.get("model_name", "resnet50")),
        num_classes=int(cfg.get("num_classes", 2)),
        pretrained=pretrained,
        freeze_backbone=freeze_backbone,
        drop_rate=drop_rate,
    ).to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    steps_per_epoch = max(1, math.ceil(len(train_loader) / grad_accum_steps))
    total_steps = max(1, epochs * steps_per_epoch)
    optimizer, scheduler = build_optimizer_and_scheduler(model, cfg, total_steps=total_steps)

    use_amp = bool(cfg.get("mixed_precision", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    output_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = output_dir / "best_model.pt"
    start_epoch = 1
    best_metric = -1.0
    best_fpr_real: Optional[float] = None
    epochs_without_improvement = 0
    history = []

    if resume_from is not None and resume_from.exists():
        res_ckpt = torch.load(resume_from, map_location=device, weights_only=False)
        if isinstance(res_ckpt, dict) and "model_state_dict" in res_ckpt:
            model.load_state_dict(res_ckpt["model_state_dict"])
            start_epoch = int(res_ckpt.get("epoch", 0)) + 1
            best_metric = float(res_ckpt.get("best_val_f1", -1.0))
            best_fpr_real = res_ckpt.get("best_val_real_fpr")
            print(f"Resumed weights from {resume_from} (previous epoch={res_ckpt.get('epoch')}, best_val_f1={best_metric})")

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        seen = 0

        for step_idx, (batch_x, batch_y, _) in enumerate(train_loader):
            batch_x = batch_x.to(device, non_blocking=True)
            batch_y = batch_y.to(device, non_blocking=True)

            with torch.amp.autocast(device.type, enabled=use_amp):
                logits = model(batch_x)
                loss = criterion(logits, batch_y) / grad_accum_steps

            scaler.scale(loss).backward()
            running_loss += float(loss.item()) * grad_accum_steps * batch_y.size(0)
            seen += batch_y.size(0)

            is_accum_boundary = ((step_idx + 1) % grad_accum_steps == 0) or ((step_idx + 1) == len(train_loader))
            if is_accum_boundary:
                scale_before = scaler.get_scale() if use_amp else 1.0
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if (not use_amp) or (scaler.get_scale() >= scale_before):
                    scheduler.step()

        train_loss = running_loss / max(1, seen)
        val_metrics = evaluate_epoch(model, val_loader, criterion, device, threshold=threshold)
        score = float(val_metrics["val_f1"] or 0.0)
        fpr_real = val_metrics["false_positive_rate_real"]
        fpr_str = f"{fpr_real:.4f}" if fpr_real is not None else "N/A"

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            **val_metrics,
        }
        history.append(record)
        print(
            f"Epoch {epoch}/{epochs} | train_loss={train_loss:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} | val_acc={val_metrics['accuracy']:.4f} | "
            f"val_f1={score:.4f} | real_fpr={fpr_str}"
        )

        if score >= best_metric:
            best_metric = score
            best_fpr_real = fpr_real
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": cfg,
                    "epoch": epoch,
                    "best_val_f1": best_metric,
                    "best_val_real_fpr": best_fpr_real,
                },
                best_ckpt_path,
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"Early stopping triggered at epoch {epoch} (patience={patience}).")
                break

    test_eval = evaluate_split_with_checkpoint(
        checkpoint_path=best_ckpt_path,
        manifest_csv=manifest_csv,
        split="test",
        threshold=threshold,
    )
    if test_eval is not None:
        (output_dir / "test_eval.json").write_text(json.dumps(test_eval, indent=2), encoding="utf-8")

    summary = {
        "best_val_f1": best_metric,
        "best_val_real_fpr": best_fpr_real,
        "checkpoint_path": str(best_ckpt_path),
        "epochs_completed": len(history),
        "test_eval": test_eval["metrics"] if test_eval else None,
        "history": history,
    }
    (output_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train TrueVision-AI classifier.")
    parser.add_argument("--config", type=Path, default=Path("configs/resnet50_baseline.yaml"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/resnet50_v0_1"))
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--resume", type=Path, default=None, help="Optional checkpoint path to resume weights from")
    args = parser.parse_args()

    cfg = load_config(args.config)
    train_model(
        cfg=cfg,
        manifest_csv=args.manifest,
        output_dir=args.output_dir,
        pretrained=not args.no_pretrained,
        resume_from=args.resume,
    )


if __name__ == "__main__":
    main()
