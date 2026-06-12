import os
from typing import Optional

import torch
from torch import nn
from torchvision import models


class TactileEncoder(nn.Module):
    def __init__(
        self,
        latent_dim: int = 512,
        backbone: str = "resnet18",
        pretrained: bool = False,
        freeze: bool = False,
        ckpt_path: Optional[str] = None,
    ):
        super().__init__()
        if backbone != "resnet18":
            raise ValueError(f"Unsupported tactile backbone: {backbone}")

        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = models.resnet18(weights=weights)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, latent_dim)
        self.latent_dim = latent_dim

        if ckpt_path:
            self.load_checkpoint(ckpt_path)

        if freeze:
            self.backbone.requires_grad_(False)

    def load_checkpoint(self, ckpt_path: str):
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Tactile encoder checkpoint not found: {ckpt_path}")

        try:
            state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        except TypeError:
            state = torch.load(ckpt_path, map_location="cpu")

        if isinstance(state, dict):
            for key in ("state_dict", "model", "model_state_dict"):
                if key in state and isinstance(state[key], dict):
                    state = state[key]
                    break

        backbone_state = {}
        for key, value in state.items():
            if key.startswith("backbone."):
                backbone_state[key[len("backbone."):]] = value
            elif not key.startswith("decoders."):
                backbone_state[key] = value

        missing, unexpected = self.backbone.load_state_dict(backbone_state, strict=False)
        if unexpected:
            print(f"[TactileEncoder] ignored unexpected keys: {unexpected[:8]}")
        if missing:
            print(f"[TactileEncoder] missing keys: {missing[:8]}")

    def forward(self, tactile_images: torch.Tensor) -> torch.Tensor:
        if tactile_images.ndim != 5:
            raise ValueError(
                f"Expected tactile_images [B, T, C, H, W], got {tuple(tactile_images.shape)}"
            )
        batch_size, num_tactile, channels, height, width = tactile_images.shape
        flat = tactile_images.reshape(batch_size * num_tactile, channels, height, width)
        latents = self.backbone(flat)
        return latents.reshape(batch_size, num_tactile, self.latent_dim)
