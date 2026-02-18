from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import load_config
from .data_pipeline import run_data_pipeline
from .evaluation import run_evaluation
from .reporting import render_report
from .training import run_training
from .utils import atomic_write_text, set_global_seed


def cmd_data(config_path: str) -> None:
    cfg = load_config(config_path)
    set_global_seed(int(cfg["project"]["seed"]), deterministic=bool(cfg["project"].get("deterministic", True)))
    out = run_data_pipeline(cfg)
    print(f"Data pipeline complete: {out}")


def cmd_train(config_path: str) -> None:
    cfg = load_config(config_path)
    set_global_seed(int(cfg["project"]["seed"]), deterministic=bool(cfg["project"].get("deterministic", True)))
    out = run_training(cfg)
    print(json.dumps(out, indent=2))


def cmd_eval(config_path: str) -> None:
    cfg = load_config(config_path)
    set_global_seed(int(cfg["project"]["seed"]), deterministic=bool(cfg["project"].get("deterministic", True)))
    out = run_evaluation(cfg)
    print(json.dumps({"systems": len(out.get("systems", []))}, indent=2))


def cmd_report(config_path: str) -> None:
    cfg = load_config(config_path)
    artifacts_dir = Path(cfg["paths"]["artifacts_dir"])
    results_path = artifacts_dir / "results.json"
    if not results_path.exists():
        raise RuntimeError(f"Missing results file: {results_path}. Run eval first.")
    data = json.loads(results_path.read_text(encoding="utf-8"))
    report_text = render_report(data)
    out = artifacts_dir / "report.md"
    atomic_write_text(report_text, out)
    print(f"Report written: {out}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="MS MARCO Matryoshka Retrieval CLI")
    sub = p.add_subparsers(dest="command", required=True)

    for name in ["data", "train", "eval", "report"]:
        sp = sub.add_parser(name)
        sp.add_argument("--config", required=True, help="Path to YAML config")

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "data":
        cmd_data(args.config)
    elif args.command == "train":
        cmd_train(args.config)
    elif args.command == "eval":
        cmd_eval(args.config)
    elif args.command == "report":
        cmd_report(args.config)
    else:
        raise RuntimeError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()
