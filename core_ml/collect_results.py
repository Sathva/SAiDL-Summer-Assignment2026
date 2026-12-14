"""Gather every run's summary.json into one CSV and print a Markdown table.

Usage (from the repo root):
    python core_ml/collect_results.py                 # scans outputs/ and multirun/
    python core_ml/collect_results.py my_runs --out results/my_runs.csv
"""
import argparse
import csv
import json
from pathlib import Path

TABLE = ["kind", "experiment_name", "attention", "pe", "context_length", "seed", "train_loss",
         "val_loss", "val_ppl", "test_ppl", "peak_memory_mb", "epoch_time_s", "train_tok_per_s",
         "inference_tok_per_s"]


def collect(roots):
    rows = []
    for root in roots:
        for path in sorted(Path(root).glob("**/summary.json")):
            rows.append({**json.loads(path.read_text()), "run_dir": str(path.parent)})
    return sorted(rows, key=lambda r: (r["kind"] != "train", r["experiment_name"],
                                       r["attention"], r["pe"], r["context_length"], r["seed"]))


def write_csv(rows, out):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, columns)
        writer.writeheader()
        writer.writerows(rows)


def markdown(rows):
    def cell(value):
        return f"{value:.4g}" if isinstance(value, float) and abs(value) < 1000 else (
            f"{value:.0f}" if isinstance(value, float) else str(value))

    lines = ["| " + " | ".join(TABLE) + " |", "|" + "---|" * len(TABLE)]
    lines += ["| " + " | ".join(cell(row.get(c, "")) for c in TABLE) + " |" for row in rows]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("roots", nargs="*", default=["outputs", "multirun"])
    parser.add_argument("--out", default="results/results.csv")
    args = parser.parse_args()
    rows = collect(args.roots)
    if not rows:
        raise SystemExit(f"No summary.json found under: {', '.join(args.roots)}")
    write_csv(rows, args.out)
    print(markdown(rows))
    print(f"\n{len(rows)} runs -> {args.out}")


if __name__ == "__main__":
    main()
