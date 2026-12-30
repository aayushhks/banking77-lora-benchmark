"""Summarize completed runs on the same split without exposing checkpoint IDs."""

import argparse
import json
from pathlib import Path

from .data import load
from .metrics import fingerprint
from .paired import paired, read_predictions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    split = parser.parse_args().split
    root = Path("runs") / split
    predictions = {}
    rows = getattr(load(), split)
    print("| Model | Accuracy | Macro F1 | Invalid | Training (s) | Peak GPU (GiB) |")
    print("|---|---:|---:|---:|---:|---:|")
    for tag in ("svm", "base", "r8", "r32"):
        path = root / tag / "metrics.json"
        if tag == "svm" and not path.exists():
            path = Path("reports") / f"{split}.json"
        if not path.exists():
            print(f"| {tag} | pending | — | — | — | — |")
            continue
        report = json.loads(path.read_text())
        if (
            report["split"] != split
            or report["split_sha256"] != fingerprint(rows)
            or report["n"] != {"test": 3080, "validation": 770}[split]
        ):
            raise ValueError(f"Incompatible split in {path}")
        if tag != "svm":
            predictions[tag] = read_predictions(
                path.with_name("predictions.jsonl"), rows
            )
        seconds = report["train_seconds"]
        elapsed = f"{seconds:.2f}" if seconds is not None else "—"
        memory = report.get("peak_gpu_memory_gib") or "—"
        print(
            f"| {tag} | {report['accuracy']:.2%} | {report['macro_f1']:.2%} | "
            f"{report['invalid']} | {elapsed} | {memory} |"
        )

    for left, right in [("base", "r8"), ("base", "r32"), ("r8", "r32")]:
        if left not in predictions or right not in predictions:
            continue
        result, changes = paired(rows, predictions[left], predictions[right])
        (root / f"{left}-to-{right}.json").write_text(
            json.dumps({"summary": result, "changes": changes}, indent=2)
        )
        print(
            f"\n**{right} vs {left}**  {result['delta_pp']:+.2f} pp "
            f"(95% paired interval {result['low']:+.2f} to {result['high']:+.2f} pp), "
            f"{result['fixed']} fixed, {result['regressed']} regressed."
        )


if __name__ == "__main__":
    main()
