from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from src.data.dataset import create_dataloader
from src.models.classifier import TrueVisionClassifier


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
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_preds = []
    all_targets = []

    for batch_x, batch_y, _ in loader:
        batch_x = batch_x.to(device, non_blocking=True)
        batch_y = batch_y.to(device, non_blocking=True)
        logits = model(batch_x)
        loss = criterion(logits, batch_y)

        bs = batch_y.size(0)
        total_loss += float(loss.item()) * bs
        total_samples += bs

        preds = torch.argmax(logits, dim=-1).cpu().numpy()
        all_preds.extend(preds.tolist())
        all_targets.extend(batch_y.cpu().numpy().tolist())

    avg_loss = total_loss / max(1, total_samples)
    acc = float(accuracy_score(all_targets, all_preds)) if all_targets else 0.0
    f1 = float(f1_score(all_targets, all_preds, pos_label=1, zero_division=0)) if all_targets else 0.0
    prec = float(precision_score(all_targets, all_preds, pos_label=1, zero_division=0)) if all_targets else 0.0
    rec = float(recall_score(all_targets, all_preds, pos_label=1, zero_division=0)) if all_targets else 0.0

    return {
        "loss": avg_loss,
        "accuracy": acc,
        "val_f1": f1,
        "precision_ai": prec,
        "recall_ai": rec,
    }


def train_model(
    cfg: Dict,
    manifest_csv: Path,
    output_dir: Path,
    pretrained: bool = True,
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

    model = TrueVisionClassifier(
        model_name=str(cfg.get("model_name", "resnet50")),
        num_classes=int(cfg.get("num_classes", 2)),
        pretrained=pretrained,
        freeze_backbone=freeze_backbone,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    steps_per_epoch = max(1, math.ceil(len(train_loader) / grad_accum_steps))
    total_steps = max(1, epochs * steps_per_epoch)
    optimizer, scheduler = build_optimizer_and_scheduler(model, cfg, total_steps=total_steps)

    use_amp = bool(cfg.get("mixed_precision", False)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    output_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = output_dir / "best_model.pt"
    best_metric = -1.0
    epochs_without_improvement = 0
    history = []

    for epoch in range(1, epochs + 1):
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
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

        train_loss = running_loss / max(1, seen)
        val_metrics = evaluate_epoch(model, val_loader, criterion, device)
        score = val_metrics["val_f1"]

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            **val_metrics,
        }
        history.append(record)
        print(
            f"Epoch {epoch}/{epochs} | train_loss={train_loss:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} | val_acc={val_metrics['accuracy']:.4f} | val_f1={score:.4f}"
        )

        if score >= best_metric:
            best_metric = score
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": cfg,
                    "epoch": epoch,
                    "best_val_f1": best_metric,
                },
                best_ckpt_path,
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"Early stopping triggered at epoch {epoch} (patience={patience}).")
                break

    summary = {
        "best_val_f1": best_metric,
        "checkpoint_path": str(best_ckpt_path),
        "epochs_completed": len(history),
        "history": history,
    }
    (output_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train TrueVision-AI baseline classifier.")
    parser.add_argument("--config", type=Path, default=Path("configs/resnet50_baseline.yaml"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/resnet50_v0_1"))
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    train_model(
        cfg=cfg,
        manifest_csv=args.manifest,
        output_dir=args.output_dir,
        pretrained=not args.no_pretrained,
    )


if __name__ == "__main__":
    main()
