from typing import Optional, Sequence, Tuple

import torch
from torch import nn


class TactileMarkerEncoder(nn.Module):
    """Encode tactile marker displacements (reference -> current) into latent vectors.

    Expected input shape: [B, num_sensors, 2, num_markers, 2]
      - dim=2 (pair): index 0 = reference grid, index 1 = current/deformed positions
      - last dim: (x, y) in pixel coordinates
    Output shape: [B, num_sensors, latent_dim]
    """

    def __init__(
        self,
        latent_dim: int = 512,
        num_markers: int = 1200,
        marker_dim: int = 2,
        hidden_dim: int = 1024,
        image_size: Sequence[int] = (240, 320),
        freeze: bool = False,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.num_markers = num_markers
        self.marker_dim = marker_dim
        self.image_size = tuple(image_size)

        self.per_marker = nn.Sequential(
            nn.Linear(marker_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, hidden_dim // 2),
        )
        self.global_mlp = nn.Sequential(
            nn.Linear(hidden_dim // 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

        if freeze:
            self.requires_grad_(False)

    def _normalize_displacement(self, delta: torch.Tensor) -> torch.Tensor:
        height, width = self.image_size
        scale = delta.new_tensor([width, height])
        return delta / scale

    def _encode_displacement(self, delta: torch.Tensor) -> torch.Tensor:
        batch_size, num_sensors, num_markers, marker_dim = delta.shape
        flat_batch = batch_size * num_sensors
        per_point = self.per_marker(delta.reshape(flat_batch, num_markers, marker_dim))
        pooled = per_point.max(dim=1).values
        return self.global_mlp(pooled).reshape(batch_size, num_sensors, self.latent_dim)

    def forward(self, tactile_markers: torch.Tensor) -> torch.Tensor:
        if tactile_markers.ndim != 5:
            raise ValueError(
                f"Expected tactile_markers [B, num_sensors, 2, num_markers, 2], "
                f"got {tuple(tactile_markers.shape)}"
            )
        delta = tactile_markers[:, :, 1] - tactile_markers[:, :, 0]
        delta = self._normalize_displacement(delta)
        return self._encode_displacement(delta)
