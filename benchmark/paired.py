"""Paired accuracy differences with a stratified bootstrap over queries."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .data import Row


def paired(
    rows: list[Row], left: list[str], right: list[str]
) -> tuple[dict, list[dict]]:
    """Estimate right minus left, holding the observed intent counts fixed."""
    groups = defaultdict(list)
    changes = []
    for i, (row, a, b) in enumerate(zip(rows, left, right, strict=True)):
        change = int(b == row.label) - int(a == row.label)
        groups[row.label].append(change)
        if change:
            changes.append(
                {
                    "index": i,
                    "actual": row.label,
                    "left": a,
                    "right": b,
                    "change": "fixed" if change > 0 else "regressed",
                }
            )
    rng = np.random.default_rng(42)
    draws = np.zeros(10000, dtype=int)
    for values in groups.values():
        # Sampling the three outcome counts is equivalent to resampling paired rows.
        counts = np.bincount(np.asarray(values) + 1, minlength=3)
        sample = rng.multinomial(len(values), counts / len(values), size=len(draws))
        draws += sample[:, 2] - sample[:, 0]
    low, high = np.quantile(100 * draws / len(rows), [0.025, 0.975])
    gains = sum(c["change"] == "fixed" for c in changes)
    losses = len(changes) - gains
    return {
        "fixed": gains,
        "regressed": losses,
        "delta_pp": 100 * (gains - losses) / len(rows),
        "low": float(low),
        "high": float(high),
    }, changes


def read_predictions(path: Path, rows: list[Row]) -> list[str]:
    """Reject incomplete or misaligned predictions before pairing."""
    result = []
    with path.open() as file:
        for index, (line, row) in enumerate(zip(file, rows, strict=True)):
            item = json.loads(line)
            if item["index"] != index or item["actual"] != row.label:
                raise ValueError(f"Misaligned row {index} in {path}")
            result.append(item["prediction"])
    return result
