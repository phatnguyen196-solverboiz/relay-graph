"""Paired ferry maps and a breadth-first search oracle."""

from collections import deque
from dataclasses import dataclass
from random import Random


@dataclass(frozen=True)
class FerryMap:
    edges: tuple[tuple[int, int], ...]
    coordinates: tuple[tuple[float, float], ...]
    goal: int
    probe: int
    bridge: tuple[int, int]
    bridge_open: bool

    @property
    def size(self):
        return len(self.coordinates)


def bfs(ferry_map):
    neighbors = [[] for _ in range(ferry_map.size)]
    for first, second in ferry_map.edges:
        neighbors[first].append(second)
        neighbors[second].append(first)
    distances = [-1] * ferry_map.size
    toward_goal = [-1] * ferry_map.size
    distances[ferry_map.goal] = 0
    pending = deque([ferry_map.goal])
    while pending:
        node = pending.popleft()
        for neighbor in sorted(neighbors[node]):
            if distances[neighbor] == -1:
                distances[neighbor] = distances[node] + 1
                toward_goal[neighbor] = node
                pending.append(neighbor)
    return distances, toward_goal


def make_pair(rng, size, *, chain=False):
    split = size // 2
    natural_edges = []
    positions = []
    for start, end in ((0, split), (split, size)):
        group_size = end - start
        for node in range(start, end):
            fraction = (node - start) / max(1, group_size - 1)
            x = (0.06 if start == 0 else 0.55) + 0.39 * fraction
            lane = (node - start) % 3
            y = (0.41, 0.68, 0.24)[lane] + rng.uniform(-0.041, 0.041)
            positions.append((round(x, 4), round(y, 4)))
            if node > start:
                natural_edges.append((node - 1, node))
            chord_rate = 0.11 if chain else 0.54
            if node - start >= 2 and rng.random() < chord_rate:
                natural_edges.append((max(start, node - rng.randint(2, 4)), node))

    # Relabel every graph while keeping the physical layout and the paired endpoints.
    labels = list(range(size))
    rng.shuffle(labels)
    def relabel(edge):
        return tuple(sorted(labels[node] for node in edge))

    bridge = relabel((split - 1, split))
    closed = tuple(sorted(relabel(edge) for edge in natural_edges))
    opened = tuple(sorted((*closed, bridge)))
    coords = [(0.0, 0.0)] * size
    for logical, physical in enumerate(labels):
        coords[physical] = positions[logical]
    goal = labels[size - 1]
    probe = labels[0]
    return (
        FerryMap(opened, tuple(coords), goal, probe, bridge, True),
        FerryMap(closed, tuple(coords), goal, probe, bridge, False),
    )


def generate_pairs(seed, count, size_range, *, chain=False):
    rng = Random(seed)
    return [make_pair(rng, rng.randint(*size_range), chain=chain) for _ in range(count)]
