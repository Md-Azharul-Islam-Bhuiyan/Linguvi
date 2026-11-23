"""AI Detector Training Scaffold with Stop-Gradient Auxiliary Probe and CutOut Masking.

Architecture: Bidirectional encoder backbone + 2-layer MLP head
(hidden_dim -> 512 -> GELU -> Dropout(0.1) -> 3 classes: Human, AI, Mixed)
+ auxiliary AIR probe head with stop-gradient.
"""

import math
import random
import torch
import torch.nn as nn
import torch.nn.functional as F


class CustomAIDetectorHead(nn.Module):
    """Custom classification head with stop-gradient auxiliary AIR probe."""

    def __init__(self, hidden_dim: int = 768, num_classes: int = 3):
        super().__init__()
        # Primary 2-layer MLP classifier head
        self.primary_mlp = nn.Sequential(
            nn.Linear(hidden_dim, 512),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(512, num_classes),
        )
        # Auxiliary AIR AI-paraphrase probe head with stop-gradient
        self.air_probe_head = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 1),
            nn.Sigmoid(),
        )

    def forward(self, pooled_features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Primary logits [batch, 3]
        primary_logits = self.primary_mlp(pooled_features)

        # Stop-gradient to ensure auxiliary probe never shifts the shared representation
        detached_features = pooled_features.detach()
        air_score = self.air_probe_head(detached_features)

        return primary_logits, air_score


def apply_cutout_masking(
    input_ids: torch.Tensor,
    mask_token_id: int,
    prob: float = 0.5,
    min_mask_ratio: float = 0.15,
    max_mask_ratio: float = 0.75,
) -> torch.Tensor:
    """Random token CutOut masking to prevent surface-cliché overfitting."""
    if random.random() > prob:
        return input_ids

    masked_ids = input_ids.clone()
    batch_size, seq_len = input_ids.shape

    for b in range(batch_size):
        mask_ratio = random.uniform(min_mask_ratio, max_mask_ratio)
        num_to_mask = int(seq_len * mask_ratio)
        if num_to_mask > 0:
            indices = random.sample(range(seq_len), num_to_mask)
            masked_ids[b, indices] = mask_token_id

    return masked_ids


def train_step(
    model: nn.Module,
    head: CustomAIDetectorHead,
    batch_inputs: torch.Tensor,
    labels: torch.Tensor,
    air_labels: Optional[torch.Tensor],
    optimizer: torch.optim.Optimizer,
) -> float:
    optimizer.zero_grad()
    # Forward pass
    pooled = model(batch_inputs) if callable(model) else batch_inputs
    logits, air_scores = head(pooled)

    loss_primary = F.cross_entropy(logits, labels)
    loss = loss_primary

    if air_labels is not None:
        loss_air = F.binary_cross_entropy(air_scores.squeeze(-1), air_labels)
        loss = loss + 0.5 * loss_air

    loss.backward()
    optimizer.step()
    return loss.item()
