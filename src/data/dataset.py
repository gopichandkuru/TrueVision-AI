from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional, Sequence, Tuple

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.preprocessing.transforms import build_eval_transforms, build_train_transforms, load_rgb_image

LABEL_TO_INDEX = {
    "real": 0,
    "ai_generated": 1,
}


class TrueVisionDataset(Dataset):
    def __init__(
        self,
        manifest_csv: Path,
        splits: Sequence[str] = ("train",),
        transform: Optional[Callable] = None,
    ) -> None:
        df = pd.read_csv(manifest_csv)
        filtered = df[
            df["split"].isin(list(splits)) & df["label"].isin(LABEL_TO_INDEX.keys())
        ].reset_index(drop=True)
        if filtered.empty:
            raise ValueError(
                f"No rows with splits={list(splits)} and binary labels {list(LABEL_TO_INDEX.keys())} in {manifest_csv}"
            )
        self.df = filtered
        self.transform = transform if transform is not None else build_eval_transforms()

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        row = self.df.iloc[idx]
        image = load_rgb_image(str(row["path_or_source_id"]))
        tensor = self.transform(image) if self.transform is not None else image
        target = LABEL_TO_INDEX[str(row["label"]).strip().lower()]
        image_id = str(row["image_id"])
        return tensor, target, image_id


def create_dataloader(
    manifest_csv: Path,
    split: str,
    batch_size: int = 8,
    image_size: int = 224,
    is_train: bool = False,
    augmentation_mode: str = "none",
    num_workers: int = 0,
) -> DataLoader:
    tfm = (
        build_train_transforms(image_size=image_size, augmentation_mode=augmentation_mode)
        if is_train
        else build_eval_transforms(image_size=image_size)
    )
    dataset = TrueVisionDataset(manifest_csv=manifest_csv, splits=(split,), transform=tfm)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=is_train,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
