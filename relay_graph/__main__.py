"""Run model training and evaluation with python -m relay_graph."""

import argparse
import json
from pathlib import Path

import torch

from .experiment import evaluate, train_models


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Expected an integer greater than zero.")
    return number


def write_report(report, output):
    output.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, indent=2, ensure_ascii=True)
    (output / "results.json").write_text(payload + "\n", encoding="utf-8")
    template = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    (output / "relay-lab.html").write_text(template.replace("__REPORT_JSON__", payload.replace("<", "\\u003c")), encoding="utf-8")

    print(f"{'Regime':18} {'Method':26} {'Balanced accuracy':>17} {'Closure pairs':>15}")
    for regime in report["regimes"].values():
        for name, record in regime["methods"].items():
            pair = record["closure_fidelity"]
            closure = f'{pair["correct"]}/{pair["total"]}'
            print(f'{regime["label"]:18} {report["method_names"][name]:26} {record["balanced_accuracy"]:17.1%} {closure:>15}')
    print(f"Report: {output / 'relay-lab.html'}")


def main():
    parser = argparse.ArgumentParser(description="Train and audit neural reachability on paired ferry maps.")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="train models and generate the interactive report")
    run.add_argument("--seed", type=int, default=74)
    run.add_argument("--updates", type=positive_int, default=180, help="optimizer updates per training arm")
    run.add_argument("--threads", type=positive_int, default=1)
    run.add_argument("--output", type=Path, default=Path("runs/relay"))
    replay = commands.add_parser("evaluate", help="generate a fresh report from a saved checkpoint")
    replay.add_argument("checkpoint", type=Path)
    replay.add_argument("--threads", type=positive_int, default=1)
    replay.add_argument("--output", type=Path, default=Path("runs/evaluation"))
    args = parser.parse_args()
    if args.command == "run":
        args.output.mkdir(parents=True, exist_ok=True)
        snapshot = train_models(seed=args.seed, updates=args.updates, threads=args.threads)
        torch.save(snapshot, args.output / "weights.pt")
    else:
        snapshot = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    report = evaluate(snapshot, args.threads)
    write_report(report, args.output)


if __name__ == "__main__":
    main()
