"""Small causal movement and key-transition policies for offline imitation."""
from typing import NamedTuple
import torch
from torch import Tensor, nn

EDGE_NONE, EDGE_PRESS, EDGE_RELEASE = 0, 1, 2


class PolicyOutput(NamedTuple):
    xy: Tensor              # [batch, ticks, 2], normalized to [0, 1]
    key_logits: Tensor      # [batch, ticks, 2 keys, 3 transitions]
    edge_offsets: Tensor    # [batch, ticks, 2 keys], fraction within this tick
    hidden: Tensor | None   # [1, batch, hidden_dim] for GRU; None for MLP


class _Heads(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.xy = nn.Linear(hidden_dim, 2)
        self.keys = nn.Linear(hidden_dim, 6)
        self.offset = nn.Linear(hidden_dim, 2)

    def forward(self, encoded: Tensor, hidden: Tensor | None) -> PolicyOutput:
        return PolicyOutput(
            self.xy(encoded).sigmoid(),
            self.keys(encoded).unflatten(-1, (2, 3)),
            self.offset(encoded).sigmoid(), hidden,
        )


class GRUPolicy(nn.Module):
    """Stream by passing the previous output's hidden state with the next tick."""
    def __init__(self, input_dim: int = 140, hidden_dim: int = 96, embed_dim: int = 64):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(input_dim, embed_dim), nn.SiLU())
        self.gru = nn.GRU(embed_dim, hidden_dim, batch_first=True)
        self.heads = _Heads(hidden_dim)

    def forward(self, features: Tensor, state: Tensor | None = None) -> PolicyOutput:
        encoded, hidden = self.gru(self.encoder(features), state)
        return self.heads(encoded, hidden)


class DenseOccupancyGRUPolicy(GRUPolicy):
    """GRU checkpoint variant with per-key held-state logits."""

    def __init__(self, input_dim: int = 37, hidden_dim: int = 64, embed_dim: int = 64):
        super().__init__(input_dim, hidden_dim, embed_dim)
        self.occupancy_head = nn.Linear(hidden_dim, 2)

    def forward(self, features: Tensor, state: Tensor | None = None):
        encoded, hidden = self.gru(self.encoder(features), state)
        return self.heads(encoded, hidden), self.occupancy_head(encoded)


class MLPPolicy(nn.Module):
    """Stateless per-tick learned baseline using the exact same input and heads."""
    def __init__(self, input_dim: int = 140, hidden_dim: int = 96):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
        )
        self.heads = _Heads(hidden_dim)

    def forward(self, features: Tensor, state: Tensor | None = None) -> PolicyOutput:
        if state is not None:
            raise ValueError("MLPPolicy does not accept a recurrent state")
        return self.heads(self.encoder(features), None)


def mask_key_logits(logits: Tensor, held: Tensor) -> Tensor:
    """Mask illegal transitions; this selects among model logits, not game actions."""
    held = held.bool()
    valid = torch.stack((torch.ones_like(held), ~held, held), dim=-1)
    return logits.masked_fill(~valid, -torch.inf)
