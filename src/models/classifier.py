from __future__ import annotations

import timm
import torch.nn as nn


class TrueVisionClassifier(nn.Module):
    def __init__(
        self,
        model_name: str = "resnet50",
        num_classes: int = 2,
        pretrained: bool = True,
        freeze_backbone: bool = False,
        drop_rate: float = 0.3,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.num_classes = num_classes
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=num_classes,
            drop_rate=drop_rate,
        )
        if freeze_backbone:
            self.set_backbone_frozen(True)

    def _classifier_params(self):
        clf = getattr(self.backbone, "get_classifier", None)
        if callable(clf):
            mod = clf()
            if isinstance(mod, nn.Module):
                return set(mod.parameters())
        for attr in ("fc", "classifier", "head"):
            mod = getattr(self.backbone, attr, None)
            if isinstance(mod, nn.Module):
                return set(mod.parameters())
        return set()

    def set_backbone_frozen(self, frozen: bool) -> None:
        head_params = self._classifier_params()
        for param in self.backbone.parameters():
            if param not in head_params:
                param.requires_grad = not frozen
            else:
                param.requires_grad = True

    def forward(self, x):
        return self.backbone(x)
