"""Part 1 models: a pretrained backbone with a classification head, optionally hierarchical.

Two configurations are compared in the report:
  * baseline  — backbone completely frozen, only the head is trained (a linear probe);
  * finetuned — the last `unfreeze` residual block(s) are trained with the head.

The hierarchical variant adds a second head that predicts the species (cat/dog)
from the same shared features, so the two levels of the label hierarchy are
learned jointly and can be evaluated separately.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models

BACKBONES = {
    "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1, 512),
    "resnet34": (models.resnet34, models.ResNet34_Weights.IMAGENET1K_V1, 512),
    "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V2, 2048),
}
# Residual stages, outermost first: unfreeze=1 trains layer4, unfreeze=2 adds layer3, ...
RESNET_STAGES = ["layer4", "layer3", "layer2", "layer1"]


class Analyzer(nn.Module):
    def __init__(
        self,
        backbone: str = "resnet18",
        n_breeds: int = 37,
        n_species: int = 2,
        hierarchical: bool = False,
        unfreeze: int = 0,
        dropout: float = 0.2,
        head_hidden: int = 0,
    ):
        super().__init__()
        if backbone not in BACKBONES:
            raise ValueError(f"backbone must be one of {sorted(BACKBONES)}")
        ctor, weights, feat_dim = BACKBONES[backbone]
        net = ctor(weights=weights)
        self.feat_dim = feat_dim
        self.backbone_name = backbone
        self.hierarchical = hierarchical
        self.unfreeze = unfreeze

        net.fc = nn.Identity()
        self.backbone = net

        self.breed_head = self._make_head(feat_dim, n_breeds, dropout, head_hidden)
        self.species_head = (
            self._make_head(feat_dim, n_species, dropout, head_hidden) if hierarchical else None
        )
        self.set_unfreeze(unfreeze)

    @staticmethod
    def _make_head(in_dim: int, out_dim: int, dropout: float, hidden: int) -> nn.Module:
        if hidden:
            return nn.Sequential(
                nn.Dropout(dropout), nn.Linear(in_dim, hidden),
                nn.ReLU(inplace=True), nn.Dropout(dropout), nn.Linear(hidden, out_dim),
            )
        return nn.Sequential(nn.Dropout(dropout), nn.Linear(in_dim, out_dim))

    # ------------------------------------------------------------------

    def set_unfreeze(self, unfreeze: int) -> None:
        """unfreeze=0 freezes the whole backbone; n>0 trains the last n residual stages."""
        self.unfreeze = unfreeze
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        trainable = RESNET_STAGES[:unfreeze]
        for name in trainable:
            for p in getattr(self.backbone, name).parameters():
                p.requires_grad_(True)
        self._trainable_stages = trainable

    def train(self, mode: bool = True):  # noqa: A003
        """Keep frozen BatchNorm layers in eval mode.

        A frozen backbone must not keep updating its running statistics, otherwise
        the "frozen" baseline silently drifts and the comparison is not clean.
        """
        super().train(mode)
        if not mode:
            return self
        frozen_prefixes = tuple(
            s for s in RESNET_STAGES if s not in self._trainable_stages
        ) + ("conv1", "bn1")
        for name, module in self.backbone.named_modules():
            if isinstance(module, nn.BatchNorm2d) and name.startswith(frozen_prefixes):
                module.eval()
        if self.unfreeze == 0:
            self.backbone.eval()
        return self

    def features(self, x: torch.Tensor) -> torch.Tensor:
        if self.unfreeze == 0:
            with torch.no_grad():
                return self.backbone(x)
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        feats = self.features(x)
        out = {"breed": self.breed_head(feats), "features": feats}
        if self.species_head is not None:
            out["species"] = self.species_head(feats)
        return out

    def param_groups(self, head_lr: float, backbone_lr: float | None = None) -> list[dict]:
        """Head trains fast; unfrozen backbone stages train slower (discriminative lr)."""
        heads = list(self.breed_head.parameters())
        if self.species_head is not None:
            heads += list(self.species_head.parameters())
        groups = [{"params": heads, "lr": head_lr, "name": "head"}]
        body = [p for p in self.backbone.parameters() if p.requires_grad]
        if body:
            groups.append({"params": body, "lr": backbone_lr if backbone_lr else head_lr * 0.1,
                           "name": "backbone"})
        return groups

    def n_trainable(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
