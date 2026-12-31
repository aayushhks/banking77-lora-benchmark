"""Compare matched predictions and estimate training token charges."""

import argparse
import json
import math
from pathlib import Path

from .data import MODEL, load
from .metrics import fingerprint, score
from .paired import paired, read_predictions

TAGS = (
    "svm",
    "base",
    "r8",
    "r32",
    "r8-short",
    "r32-short",
    "r32-cosine",
    "r32-cosine-short",
)
PROMPT_PAIRS = (
    ("r8", "r8-short"),
    ("r32", "r32-short"),
    ("r32-cosine", "r32-cosine-short"),
)
PAIRS = (
    ("base", "r8"),
    ("base", "r32"),
    ("r8", "r32"),
    *PROMPT_PAIRS,
    ("r32-short", "r32-cosine-short"),
    ("r32", "r32-cosine"),
    ("r8-short", "r32-short"),
)


def prompt_verdict(low: float, high: float) -> str:
    """Assess short minus full accuracy in percentage points on the test set."""
    if low > -1.0:
        return "passes"
    if high < -1.0:
        return "loss exceeds margin"
    return "inconclusive"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--usd-per-million", type=float, default=0.37)
    args = parser.parse_args()
    rate = args.usd_per_million
    if not math.isfinite(rate) or rate < 0:
        parser.error("Expected a finite nonnegative rate")
    split = args.split
    root = Path("runs") / split
    predictions = {}
    ds = load()
    rows = getattr(ds, split)
    digest = fingerprint(rows)
    print(
        f"Estimated adapter training at ${rate:g}/M tokens. Excludes session and inference fees."
    )
    print(
        "| Model | Accuracy | Macro F1 | Invalid | Train (s) | Peak GPU (GiB) | Train tokens | Est. USD |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for tag in TAGS:
        path = root / tag / "metrics.json"
        if tag == "svm" and not path.exists():
            path = Path("reports") / f"{split}.json"
        if not path.exists():
            print(f"| {tag} | pending | — | — | — | — | — | — |")
            continue
        report = json.loads(path.read_text())
        if (
            report["split"] != split
            or report["split_sha256"] != digest
            or report["n"] != len(rows)
        ):
            raise ValueError(f"Incompatible split in {path}")
        if tag != "svm":
            if (
                report["model"] != MODEL
                or report["variant"] != tag
                or report.get("no_labels", False) != tag.endswith("-short")
            ):
                raise ValueError(f"Unexpected model or prompt in {path}")
            pred = read_predictions(path.with_name("predictions.jsonl"), rows)
            checks = score(rows, pred, ds.labels)
            if any(
                not math.isclose(checks[k], report[k])
                for k in ("accuracy", "macro_f1", "correct", "invalid")
            ):
                raise ValueError(f"Predictions do not reproduce metrics in {path}")
            predictions[tag] = pred
        seconds = report["train_seconds"]
        elapsed = f"{seconds:.2f}" if seconds is not None else "—"
        memory = report.get("peak_gpu_memory_gib") or "—"
        tokens = report.get("train_tokens") if tag.startswith("r") else None
        amount = "—" if tokens is None else f"{tokens * rate / 1e6:.4f}"
        count = "—" if tokens is None else f"{tokens:,}"
        print(
            f"| {tag} | {report['accuracy']:.2%} | {report['macro_f1']:.2%} | "
            f"{report['invalid']} | {elapsed} | {memory} | {count} | {amount} |"
        )

    for left, right in PAIRS:
        if left not in predictions or right not in predictions:
            continue
        result, changes = paired(rows, predictions[left], predictions[right])
        if split == "test" and (left, right) in PROMPT_PAIRS:
            result["margin_pp"] = -1.0
            result["verdict"] = prompt_verdict(result["low"], result["high"])
        (root / f"{left}-to-{right}.json").write_text(
            json.dumps({"summary": result, "changes": changes}, indent=2)
        )
        print(
            f"\n**{right} vs {left}**  {result['delta_pp']:+.2f} pp "
            f"(95% paired interval {result['low']:+.2f} to {result['high']:+.2f} pp), "
            f"{result['fixed']} fixed, {result['regressed']} regressed."
        )
        if "verdict" in result:
            print(f"One-point test margin: {result['verdict']}.")


if __name__ == "__main__":
    main()
