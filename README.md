# RelayGraph

**A neural reachability experiment with one-edge counterfactuals.** A crossing closes between two groups of ferry stops. How many message-passing steps does a learned model need to update both sides of the map?

The lab compares two tied-weight graph networks and an edge-blind baseline. One graph network trains from final connectivity labels. The other also learns from intermediate breadth-first search (BFS) traces. Two evaluation-time depth interventions reuse the trace model's weights.

## Open the lab

Open `docs/relay-lab.html` in a browser to use the included run. Change the model, close the crossing, and inspect a stop to see the model probability and the exact BFS route. The page includes the full holdout summary and works offline. To open through a localhost URL, run `python -m http.server 8045 --bind 127.0.0.1 --directory docs` and visit [the demo](http://127.0.0.1:8045/relay-lab.html).

![RelayGraph shows a 19-hop oracle route to the destination while the 8-step model predicts the inspected stop is cut off](docs/demo.png)

## Reproduce the experiment

Use Python 3.11 or newer with a compatible PyTorch build. The checked run used PyTorch 2.14.1 CPU and one thread. For a CPU-only installation, use the [official PyTorch installer instructions](https://pytorch.org/get-started/locally/).

```bash
python -m pip install -r requirements.txt
python -m relay_graph run
python -m relay_graph evaluate docs/weights.pt
python -m unittest discover -s tests -v
```

`run` trains from scratch, writes a checkpoint, and generates `results.json` and the interactive HTML under `runs/relay/`. The optional `--updates` flag changes the number of optimizer updates per model. `evaluate` regenerates the benchmark and HTML from a checkpoint with `torch.load(..., weights_only=True)`. A quick execution check is `python -m relay_graph run --updates 3 --output runs/smoke`.

## Experiment design

Each pair uses the same randomly relabeled stops and destination. The open map joins two communities through one crossing. The closed map removes that edge. Coordinates are provided to the viewer. The model sees only the adjacency matrix and the destination bit at each stop. A deterministic BFS oracle computes the shortest paths and generates labels.

The GNN averages neighboring states, applies a learned message projection, and updates each node with the same GRU cell at every step. Each readout predicts reachability from one node's hidden state. The trace arm combines terminal connectivity loss with an auxiliary binary target at step `t` for being within `t` hops of the destination. Both GNNs start from identical weights and see the same sampled batches. The baseline reads the destination bit through a per-node MLP.

Training uses 400 maps with 10–14 stops. The first holdout has 160 maps drawn from the same regime. The second has 160 maps with 22–32 stops and fewer shortcuts. The train and holdout generators use separate seed streams. All reported scores exclude the known destination. Balanced accuracy averages reachable and disconnected recall. Closure fidelity requires a correct open prediction and a correct closed prediction for the same stop whose oracle status changed.

The report includes recall by oracle distance and Brier score in JSON. Thresholds are fixed at 0.5. The 2-step and 16-step interventions on the trace model reuse the 8-step training checkpoint. A node can receive graph information from at most `t` hops away after `t` message-passing steps. Extra steps extend that structural limit. Their measured value depends on what the recurrence learned.

In the report's **Trace depth sweep**, all 16 rows reuse the trace model's weights and the selected holdout. The two recall columns split reachable stops at the current step's BFS distance, so their denominators change by depth. False positives count predictions on disconnected stops, and closure fidelity checks paired predictions for stops disconnected by the crossing. These last two denominators stay fixed, which makes the trade-off across depth visible.

## Results from the included run

| Method | Standard balanced accuracy | Long balanced accuracy | Long recall at 9+ hops | Long closure fidelity |
| --- | ---: | ---: | ---: | ---: |
| Node-only MLP | 50.0% | 50.0% | 0/1,528 | 0/1,039 |
| Final-only GNN, 8 steps | 98.7% | 74.6% | 0/1,528 | 7/1,039 |
| Trace-trained GNN, 2 steps | 71.8% | 56.1% | 0/1,528 | 0/1,039 |
| Trace-trained GNN, 8 steps | 99.0% | 74.9% | 0/1,528 | 7/1,039 |
| Trace-trained GNN, 16 steps | 100.0% | 91.0% | 979/1,528 | 490/1,039 |

On the long holdout at depth 16, the trace model recalled 2,492 of 2,516 stops within its 16-hop horizon. Its 549 reachable misses include 525 beyond that horizon and 24 within it. There were no disconnected false positives at depth 16. The standard result comes from a toy generator with unweighted, undirected edges, and the holdout shift varies both graph size and shortcut density. The BFS oracle remains exact on these maps.

## Research

- Message-passing networks provide the framework for learned aggregation and updates over graphs. [Gilmer et al., ICML 2017](https://proceedings.mlr.press/v70/gilmer17a.html)
- CLRS provides a benchmark for learned classical algorithms and motivates measuring generalization on larger inputs. The ferry maps and labels in this repo are generated independently. [Veličković et al., ICML 2022](https://proceedings.mlr.press/v162/velickovic22a.html)
- Long-distance signals can be compressed at narrow cuts, which motivated the topology stress case. [Alon and Yahav, ICLR 2021](https://arxiv.org/abs/2006.05205)
