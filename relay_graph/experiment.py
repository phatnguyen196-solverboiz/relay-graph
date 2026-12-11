"""Train and compare neural reachability models and evaluate closure response."""

from dataclasses import asdict
from itertools import chain
import time

import torch
from torch import nn

from .graphs import bfs, generate_pairs
from .model import NodeOnly, RelayGNN, pack


WIDTH = 20
TRAIN_STEPS = 8
MODEL_NAMES = {
    "node": "Node-only MLP",
    "end8": "Final-only · 8 steps",
    "trace2": "Trace-trained · 2 steps",
    "trace8": "Trace-trained · 8 steps",
    "trace16": "Trace-trained · 16 steps",
}
REGIMES = {
    "standard": ("Standard routes", 211, (10, 14), False),
    "long": ("Long bottlenecks", 419, (22, 32), True),
}


def balanced_bce(logits, targets):
    losses = nn.functional.binary_cross_entropy_with_logits(logits, targets.float(), reduction="none")
    positive = (losses * targets).sum(-1) / targets.sum(-1).clamp(min=1)
    negative = (losses * ~targets).sum(-1) / (~targets).sum(-1).clamp(min=1)
    return (positive + negative).mean() / 2


def train_models(*, seed, updates, threads):
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    train = pack(list(chain.from_iterable(generate_pairs(seed + 17, 200, (10, 14)))))
    models = {
        "node": NodeOnly(WIDTH),
        "end": RelayGNN(WIDTH),
        "trace": RelayGNN(WIDTH),
    }
    models["trace"].load_state_dict(models["end"].state_dict())
    generator = torch.Generator().manual_seed(seed + 29)
    batches = [torch.randint(train.mask.shape[0], (24,), generator=generator) for _ in range(updates)]
    histories = {}
    timer = time.perf_counter()
    for name, model in models.items():
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.006, weight_decay=0.001)
        history = []
        for step, indices in enumerate(batches, start=1):
            batch = train.take(indices)
            target = batch.distances[batch.mask] >= 0
            if name == "node":
                loss = balanced_bce(model(batch.source)[batch.mask][None, :], target[None, :])
            else:
                predictions = model(batch.source, batch.adjacency, TRAIN_STEPS)[:, batch.mask]
                loss = balanced_bce(predictions[-1:], target[None, :])
                if name == "trace":
                    distances = batch.distances[batch.mask][None, :]
                    horizon = torch.arange(1, TRAIN_STEPS)[:, None]
                    at_horizon = (distances >= 0) & (distances <= horizon)
                    loss = 0.55 * loss + 0.45 * balanced_bce(predictions[:-1], at_horizon)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            if step == 1 or step == updates or step % 20 == 0:
                history.append({"step": step, "loss": round(loss.item(), 6)})
        histories[name] = history
        print(f"{name:>5} | {history[0]['loss']:.4f} to {history[-1]['loss']:.4f}", flush=True)
    return {
        "format": 1,
        "seed": seed,
        "updates": updates,
        "train_seconds": round(time.perf_counter() - timer, 2),
        "parameters": {name: sum(p.numel() for p in model.parameters()) for name, model in models.items()},
        "histories": histories,
        "weights": {name: model.state_dict() for name, model in models.items()},
    }


@torch.inference_mode()
def probabilities(snapshot, batch):
    node, end, trace = NodeOnly(WIDTH), RelayGNN(WIDTH), RelayGNN(WIDTH)
    for name, model in (("node", node), ("end", end), ("trace", trace)):
        model.load_state_dict(snapshot["weights"][name])
        model.eval()
    trace_probabilities = trace(batch.source, batch.adjacency, 16).sigmoid()
    return {
        "node": node(batch.source).sigmoid(),
        "end8": end(batch.source, batch.adjacency, 8)[-1].sigmoid(),
        "trace2": trace_probabilities[1],
        "trace8": trace_probabilities[7],
        "trace16": trace_probabilities[15],
    }, trace_probabilities


def count_rate(prediction, selection):
    return {"correct": int((prediction & selection).sum()), "total": int(selection.sum())}


def score(prob, batch):
    real = batch.mask & (batch.source.squeeze(-1) == 0)
    predicted = prob > 0.5
    distance = batch.distances
    reachable = distance > 0
    correct_positive = count_rate(predicted, real & reachable)
    correct_negative = count_rate(~predicted, real & ~reachable)
    balanced_accuracy = (
        correct_positive["correct"] / correct_positive["total"]
        + correct_negative["correct"] / correct_negative["total"]
    ) / 2
    flips = real[::2] & real[1::2] & reachable[::2] & ~reachable[1::2]
    return {
        "balanced_accuracy": round(balanced_accuracy, 6),
        "brier": round(((prob[real] - reachable[real].float()) ** 2).mean().item(), 6),
        "positive": correct_positive,
        "negative": correct_negative,
        "hop_1_2": count_rate(predicted, real & (distance >= 1) & (distance <= 2)),
        "hop_3_8": count_rate(predicted, real & (distance >= 3) & (distance <= 8)),
        "hop_9_plus": count_rate(predicted, real & (distance >= 9)),
        "closure_fidelity": count_rate(predicted[::2] & ~predicted[1::2], flips),
    }


def depth_profile(trace_probabilities, batch):
    real = batch.mask & (batch.source.squeeze(-1) == 0)
    distance = batch.distances
    reachable = real & (distance > 0)
    disconnected = real & (distance < 0)
    closure = reachable[::2] & disconnected[1::2]
    rows = []
    for depth, probability in enumerate(trace_probabilities, 1):
        predicted = probability > 0.5
        rows.append({
            "depth": depth,
            "within_horizon_recall": count_rate(predicted, reachable & (distance <= depth)),
            "beyond_horizon_recall": count_rate(predicted, reachable & (distance > depth)),
            "disconnected_false_positives": count_rate(predicted, disconnected),
            "closure_fidelity": count_rate(predicted[::2] & ~predicted[1::2], closure),
        })
    return rows


def board_example(snapshot, pair):
    outputs, _ = probabilities(snapshot, pack(pair))
    records = []
    for index, ferry_map in enumerate(pair):
        record = asdict(ferry_map)
        record["distances"], record["toward_goal"] = bfs(ferry_map)
        record["probability"] = {
            name: [round(value, 5) for value in prob[index, :ferry_map.size].tolist()]
            for name, prob in outputs.items()
        }
        records.append(record)
    return records


def evaluate(snapshot, threads):
    torch.set_num_threads(threads)
    if snapshot.get("format") != 1:
        raise ValueError("Unsupported checkpoint format.")
    scores, examples = {}, {}
    for key, (label, offset, sizes, chain_only) in REGIMES.items():
        pairs = generate_pairs(snapshot["seed"] + offset, 80, sizes, chain=chain_only)
        batch = pack(list(chain.from_iterable(pairs)))
        predictions, trace = probabilities(snapshot, batch)
        scores[key] = {
            "label": label,
            "graphs": len(pairs) * 2,
            "minimum_nodes": sizes[0],
            "maximum_nodes": sizes[1],
            "methods": {name: score(prob, batch) for name, prob in predictions.items()},
            "trace_depth_profile": depth_profile(trace, batch),
        }
        examples[key] = board_example(snapshot, pairs[0])
    return {
        "seed": snapshot["seed"],
        "updates": snapshot["updates"],
        "train_seconds": snapshot["train_seconds"],
        "parameters": snapshot["parameters"],
        "histories": snapshot["histories"],
        "method_names": MODEL_NAMES,
        "regimes": scores,
        "examples": examples,
    }
