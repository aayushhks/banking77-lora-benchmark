"""Strict classification scoring with error diagnostics."""

import hashlib
import json
from collections import Counter
from pathlib import Path

from sklearn.metrics import accuracy_score, f1_score

from .data import Row

DEPOSIT = "balance_not_updated_after_cheque_or_cash_deposit"
TRANSFER = "balance_not_updated_after_bank_transfer"


def intent_diagnostics(gold: list[str], predictions: list[str]) -> dict:
    """Track deposit recall and false positives across all evaluated intents."""
    counts = Counter(zip(gold, predictions, strict=True))
    total = gold.count(DEPOSIT)
    predicted = predictions.count(DEPOSIT)
    hits = counts[DEPOSIT, DEPOSIT]
    return {
        "zero_recall_intents": sorted(y for y in set(gold) if not counts[y, y]),
        "deposit": {
            "correct": hits,
            "total": total,
            "predicted": predicted,
            "recall": hits / total if total else None,
            "precision": hits / predicted if predicted else None,
            "as_bank_transfer": counts[DEPOSIT, TRANSFER],
            "bank_transfer_as_deposit": counts[TRANSFER, DEPOSIT],
        },
    }


def score(rows: list[Row], predictions: list[str], labels: list[str]) -> dict:
    """Count unknown outputs as misses and average F1 over the fixed label set."""
    gold = [r.label for r in rows]
    errors = Counter(
        (y, p if p in labels else "<invalid>")
        for y, p in zip(gold, predictions, strict=True)
        if y != p
    )
    return {
        **intent_diagnostics(gold, predictions),
        "n": len(rows),
        "correct": sum(y == p for y, p in zip(gold, predictions, strict=True)),
        "accuracy": accuracy_score(gold, predictions),
        "macro_f1": float(
            f1_score(gold, predictions, labels=labels, average="macro", zero_division=0)
        ),
        "invalid": sum(p not in labels for p in predictions),
        "confusions": [
            {"actual": y, "predicted": p, "count": n}
            for (y, p), n in errors.most_common(5)
        ],
    }


def fingerprint(rows: list[Row]) -> str:
    """Identify the exact ordered evaluation set without storing raw queries."""
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode()).hexdigest()


def record(
    folder: Path, rows: list[Row], predictions: list[str], labels: list[str], **details
) -> None:
    """Write aligned predictions and a compact aggregate report."""
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "predictions.jsonl").open("w") as file:
        for i, (row, pred) in enumerate(zip(rows, predictions, strict=True)):
            print(
                json.dumps({"index": i, "actual": row.label, "prediction": pred}),
                file=file,
            )
    result = json.dumps(
        {
            **details,
            "split_sha256": fingerprint(rows),
            **score(rows, predictions, labels),
        },
        indent=2,
    )
    (folder / "metrics.json").write_text(result + "\n")
    print(result)
