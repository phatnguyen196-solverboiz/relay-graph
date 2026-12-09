"""Tied recurrent neighborhood aggregation with optional trace supervision."""

from dataclasses import dataclass

import torch
from torch import nn

from .graphs import bfs


@dataclass
class Batch:
    source: torch.Tensor
    adjacency: torch.Tensor
    distances: torch.Tensor
    mask: torch.Tensor

    def take(self, indices):
        return Batch(self.source[indices], self.adjacency[indices], self.distances[indices], self.mask[indices])


def pack(maps):
    size = max(ferry_map.size for ferry_map in maps)
    source = torch.zeros((len(maps), size, 1))
    adjacency = torch.zeros((len(maps), size, size))
    distances = torch.full((len(maps), size), -1, dtype=torch.long)
    mask = torch.zeros((len(maps), size), dtype=torch.bool)
    for row, ferry_map in enumerate(maps):
        source[row, ferry_map.goal, 0] = 1.0
        mask[row, :ferry_map.size] = True
        distances[row, :ferry_map.size] = torch.tensor(bfs(ferry_map)[0])
        if ferry_map.edges:
            first, second = torch.tensor(ferry_map.edges).T
            adjacency[row, first, second] = 1.0
            adjacency[row, second, first] = 1.0
    return Batch(source, adjacency, distances, mask)


class NodeOnly(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(1, width), nn.SiLU(), nn.Linear(width, 1))

    def forward(self, source):
        return self.network(source).squeeze(-1)


class RelayGNN(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.encode = nn.Linear(1, width)
        self.message = nn.Linear(width, width, bias=False)
        self.update = nn.GRUCell(width + 1, width)
        self.readout = nn.Linear(width, 1)

    def forward(self, source, adjacency, steps):
        """Return node-level logits after each message-passing step."""
        if steps < 1:
            raise ValueError("At least one propagation step is required.")
        shape = source.shape[:2]
        normalized = adjacency / adjacency.sum(-1, keepdim=True).clamp(min=1)
        state = torch.tanh(self.encode(source))
        predictions = []
        for _ in range(steps):
            received = torch.bmm(normalized, self.message(state))
            state = self.update(torch.cat((received, source), dim=-1).flatten(0, 1), state.flatten(0, 1))
            state = state.reshape(*shape, -1)
            predictions.append(self.readout(state).squeeze(-1))
        return torch.stack(predictions, dim=0)
