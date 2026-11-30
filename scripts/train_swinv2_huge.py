import argparse
import gc
from pathlib import Path
import random
import numpy as np
import pandas as pd
from PIL import Image
import timm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
import yaml


LABEL_MAP = {"real": 0, "ai_generated": 1, "fake": 1, "ai": 1}
PATH_CANDIDATES = ("path_or_source_id", "path", "image_path", "img_path", "filepath", "file_path", "image", "file")
LABEL_CANDIDATES = ("label", "target", "class", "category", "is_fake", "y")
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def detect_column(columns, candidates, kind: str) -> str:
    lower_map = {str(c).lower().strip(): c for c in columns}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    raise KeyError(f"Could not find {kind} column in {list(columns)}. Expected one of {candidates}.")


def resolve_label(val) -> int:
    if isinstance(val, (int, np.integer)):
        return int(val)
    s = str(val).strip().lower()
    if s in LABEL_MAP:
        return LABEL_MAP[s]
    if s.isdigit():
        return int(s)
    raise ValueError(f"Unsupported label value: {val}")


class ManifestImageDataset(Dataset):
    def __init__(self, manifest_path: Path, transform) -> None:
        self.df = pd.read_csv(manifest_path)
        self.path_col = detect_column(self.df.columns, PATH_CANDIDATES, "image path")
        self.label_col = detect_column(self.df.columns, LABEL_CANDIDATES, "label")
        self.transform = transform

        self._file_index = {}
        for root_dir in (Path("data"), Path("runs"), Path("exports")):
            if root_dir.exists():
                for p in root_dir.rglob("*"):
                    if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                        self._file_index.setdefault(p.name.lower(), p)
                        self._file_index.setdefault(p.stem.lower(), p)

    def _resolve_image_path(self, row) -> Path:
        raw_val = str(row[self.path_col]).strip()
        p = Path(raw_val)
        if p.exists() and p.is_file():
            return p

        for prefix in (Path("."), Path("data"), Path("data/raw")):
            cand = prefix / raw_val
            if cand.exists() and cand.is_file():
                return cand

        for key_col in ("image_id", "file_hash"):
            if key_col in self.df.columns:
                k = str(row[key_col]).strip().lower()
                if k in self._file_index:
                    return self._file_index[k]
                for ext in IMAGE_EXTS:
                    if (k + ext) in self._file_index:
                        return self._file_index[k + ext]

        raise FileNotFoundError(f"Could not resolve local image file for row ({self.path_col}={raw_val}).")

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_path = self._resolve_image_path(row)
        label = resolve_label(row[self.label_col])
        with Image.open(img_path) as img:
            image = img.convert("RGB")
        return self.transform(image), torch.tensor(label, dtype=torch.long)


def build_transforms(img_size: int, is_train: bool):
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    if is_train:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


def evaluate(model, loader, criterion, device, max_batches: int = 0):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for step, (images, labels) in enumerate(loader, start=1):
            if max_batches and step > max_batches:
                break
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * labels.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return total_loss / max(total, 1), correct / max(total, 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/swinv2_huge_192.yaml")
    parser.add_argument("--train-manifest", default=None)
    parser.add_argument("--val-manifest", default=None)
    parser.add_argument("--device", default="cpu", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--max-batches", type=int, default=0)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    seed_everything(int(cfg["train"]["seed"]))

    if args.device == "cpu":
        device = torch.device("cpu")
    elif args.device == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    img_size = int(cfg["model"]["img_size"])
    model_name = cfg["model"]["name"]
    freeze_backbone = bool(cfg["model"].get("freeze_backbone", True))

    model = timm.create_model(
        model_name,
        pretrained=bool(cfg["model"].get("pretrained", True)),
        num_classes=int(cfg["model"].get("num_classes", 2)),
    )
    gc.collect()

    if freeze_backbone:
        for name, param in model.named_parameters():
            param.requires_grad = ("head" in name) or ("fc" in name) or ("classifier" in name)

    model.to(device)
    gc.collect()

    train_csv = Path(args.train_manifest or cfg["data"]["train_manifest"])
    val_csv = Path(args.val_manifest or cfg["data"]["val_manifest"])

    train_ds = ManifestImageDataset(train_csv, build_transforms(img_size, is_train=True))
    val_ds = ManifestImageDataset(val_csv, build_transforms(img_size, is_train=False))

    batch_size = int(cfg["data"]["batch_size"])
    grad_accum = int(cfg["data"]["grad_accum_steps"])
    num_workers = int(cfg["data"].get("num_workers", 0))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=False)

    criterion = nn.CrossEntropyLoss()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=float(cfg["train"]["lr"]),
        weight_decay=float(cfg["train"]["weight_decay"]),
    )

    out_dir = Path(cfg["train"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / cfg["train"]["checkpoint_name"]

    best_val_acc = -1.0
    epochs = int(cfg["train"]["epochs"])

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        steps_run = 0

        for step, (images, labels) in enumerate(train_loader, start=1):
            if args.max_batches and step > args.max_batches:
                break
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels) / grad_accum
            loss.backward()
            running_loss += loss.item() * grad_accum
            steps_run = step

            if step % grad_accum == 0:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        val_loss, val_acc = evaluate(model, val_loader, criterion, device, max_batches=args.max_batches)
        print(
            f"Epoch {epoch}/{epochs} | train_loss={running_loss / max(steps_run, 1):.4f} "
            f"| val_loss={val_loss:.4f} | val_acc={val_acc:.4f}"
        )

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "model_name": model_name,
                    "img_size": img_size,
                    "label_map": {"real": 0, "ai_generated": 1},
                    "state_dict": model.state_dict(),
                },
                ckpt_path,
            )
            gc.collect()

    size_gb = ckpt_path.stat().st_size / (1024 ** 3)
    print(f"Saved checkpoint: {ckpt_path} ({size_gb:.2f} GB)")


if __name__ == "__main__":
    main()
