"""Reproduce the published test comparison from grouped label counts, offline."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from .compare import prompt_verdict
from .data import Row
from .metrics import fingerprint, score
from .paired import paired, read_predictions

REPORTS = Path("reports")
TABLE = REPORTS / "paired-counts.csv"
TAGS = ("r32-cosine", "r32-cosine-short")
HEADER = ("actual", "full", "short", "count")
INVALID = "<invalid>"


def aggregate(rows, full, short, labels):
    """Keep the first-seen order of intents for the seeded stratified bootstrap."""
    allowed = set(labels)
    return Counter(
        (row.label, a if a in allowed else INVALID, b if b in allowed else INVALID)
        for row, a, b in zip(rows, full, short, strict=True)
    )


def read_counts(path):
    """Reject ambiguous or incomplete grouped rows."""
    counts = {}
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.reader(file)
        if tuple(next(reader, [])) != HEADER:
            raise ValueError("Unexpected count table header")
        for y, a, b, n in reader:
            key = (y, a, b)
            if key in counts or not 1 <= int(n) <= 40:
                raise ValueError("Invalid or duplicate count")
            counts[key] = int(n)
    return counts


def verify(counts, reports, expected):
    """Recover both scores and the paired interval without any customer text."""
    support = Counter()
    for (y, _, _), n in counts.items():
        support[y] += n
    if len(support) != 77 or set(support.values()) != {40}:
        raise ValueError("Expected 40 examples per Banking77 intent")
    allowed = set(support) | {INVALID}
    rows, full, short = [], [], []
    for (y, a, b), n in counts.items():
        if a not in allowed or b not in allowed:
            raise ValueError("Unknown output must be redacted")
        rows.extend([Row("", y)] * n)
        full.extend([a] * n)
        short.extend([b] * n)
    for pred, report in zip((full, short), reports, strict=True):
        result = score(rows, pred, sorted(support))
        for field in ("n", "correct", "invalid", "deposit", "zero_recall_intents"):
            if result[field] != report[field]:
                raise ValueError(f"Mismatch in {field}")
        for field in ("accuracy", "macro_f1"):
            if abs(result[field] - report[field]) > 1e-12:
                raise ValueError(f"Mismatch in {field}")
    stats, _ = paired(rows, full, short)
    for field in ("fixed", "regressed", "delta_pp"):
        if stats[field] != expected[field]:
            raise ValueError(f"Mismatch in {field}")
    for bound in ("low", "high"):
        if round(stats[bound], 2) != expected[f"{bound}_pp_rounded"]:
            raise ValueError(f"Mismatch in {bound} endpoint")
    verdict = prompt_verdict(stats["low"], stats["high"])
    if verdict != expected["verdict"]:
        raise ValueError("Mismatch in margin decision")
    return stats, verdict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--export", action="store_true", help="Build counts from local test predictions"
    )
    args = parser.parse_args()
    reports = [json.loads((REPORTS / f"{tag}-test.json").read_text()) for tag in TAGS]
    expected = json.loads((REPORTS / "paired-test.json").read_text())
    if args.export:
        from .data import load

        ds = load()
        digest = fingerprint(ds.test)
        predictions = []
        for tag, report in zip(TAGS, reports, strict=True):
            folder = Path("runs") / "test" / tag
            original = json.loads((folder / "metrics.json").read_text())
            original.pop("checkpoint", None)
            if original != report or report["split_sha256"] != digest:
                raise ValueError(f"Local run differs from published result for {tag}")
            predictions.append(read_predictions(folder / "predictions.jsonl", ds.test))
        counts = aggregate(ds.test, *predictions, ds.labels)
    else:
        counts = read_counts(TABLE)
    stats, verdict = verify(counts, reports, expected)
    if args.export:
        with TABLE.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(HEADER)
            writer.writerows((*key, n) for key, n in counts.items())
    print(
        f"Verified both test scores. Short minus full {stats['delta_pp']:+.2f} pp "
        f"(95% interval {stats['low']:+.2f} to {stats['high']:+.2f} pp). Margin {verdict}."
    )


if __name__ == "__main__":
    main()
