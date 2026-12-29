"""Inspect a saved four-server benchmark or compare it with a previous run."""

import argparse
import json
from pathlib import Path

from inference_engine.public_benchmark import comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--max-drop", type=float, help="fail on a throughput drop above this percent")
    args = parser.parse_args()
    if args.max_drop is not None and (not args.baseline or not 0 <= args.max_drop <= 100):
        parser.error("--max-drop requires a baseline and a percentage between 0 and 100")
    data = json.loads(args.result.read_text())
    baseline = json.loads(args.baseline.read_text()) if args.baseline else None
    failed = False
    print("engine     C    tok/s    first ms    total ms    p95 ms    exact   adjusted   change")
    for row in comparison(data, baseline):
        n = row["requests"]
        exact = adjusted = change = "-"
        if "output_sha256" in row:
            exact = f"{row['output_sha256']}/{n}"
            adjusted = f"{row['without_initial_space_sha256']}/{n}"
        if baseline:
            change = f"{row['change_pct']:+.1f}%"
            if args.max_drop is not None and row["change_pct"] < -args.max_drop:
                failed = True
        print(f"{row['engine']:8} {row['concurrency']:3} {row['output_tps']:8.2f}"
              f" {row['first_text_ms']['median']:11.2f} {row['latency_ms']['median']:11.2f}"
              f" {row['latency_ms']['p95']:9.2f} {exact:>8} {adjusted:>10} {change:>8}")
    if failed:
        raise SystemExit("throughput regression exceeds threshold")


if __name__ == "__main__":
    main()
