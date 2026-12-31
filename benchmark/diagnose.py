"""Inspect stored validation results. Optionally probe one existing adapter on training inputs."""

import argparse
import asyncio
import json
import os
from collections import Counter
from getpass import getpass
from pathlib import Path

from looper_sdk import ServiceClient

from .data import MODEL, Row, load
from .looper import PROJECT, RUNS, evaluate
from .metrics import DEPOSIT, TRANSFER, fingerprint, score
from .paired import read_predictions
from .prompt import MAX_REPLY, Prompt

TAGS = ("r8", "r32", "r8-short", "r32-short")


def audit_targets(rows: list[Row], prompt: Prompt) -> None:
    """Reconstruct the actual assistant targets and check every loss mask."""
    for row in rows:
        data = prompt.example(row)
        n = len(prompt.query(row.text))
        answer = list(data.tokens[n:])
        if (
            list(data.weights) != [0] * n + [1] * len(answer)
            or not answer
            or answer[-1] != prompt.end
            or len(answer) > MAX_REPLY
            or prompt.decode(answer) != row.label
        ):
            raise ValueError(f"Unexpected encoded label or weights for {row.label}")


def counts(rows: list[Row], predictions: list[str]) -> Counter:
    """Count the exact outputs for true deposit queries."""
    return Counter(
        pred
        for row, pred in zip(rows, predictions, strict=True)
        if row.label == DEPOSIT
    )


def validation(ds, root: Path, *, cosine: bool = False) -> str:
    """Check the selected validation files and locate the matched short checkpoint."""
    digest = fingerprint(ds.validation)
    target = "r32-cosine-short" if cosine else "r32-short"
    tags = list(TAGS)
    if cosine:
        tags.append(target)
        if (root / "r32-cosine" / "metrics.json").exists():
            tags.append("r32-cosine")
    for tag in tags:
        folder = root / tag
        meta = json.loads((folder / "metrics.json").read_text())
        if (
            meta["variant"] != tag
            or meta["model"] != MODEL
            or meta["split"] != "validation"
            or meta["split_sha256"] != digest
            or meta.get("no_labels", False) != tag.endswith("-short")
        ):
            raise ValueError(f"Mismatched validation metadata for {tag}")
        pred = read_predictions(folder / "predictions.jsonl", ds.validation)
        result = score(ds.validation, pred, ds.labels)
        if any(result[k] != meta[k] for k in ("correct", "invalid", "n")):
            raise ValueError(f"Mismatched predictions for {tag}")
        tally = counts(ds.validation, pred)
        hits = Counter(
            r.label for r, p in zip(ds.validation, pred, strict=True) if r.label == p
        )
        missing = [label for label in ds.labels if not hits[label]]
        print(
            f"{tag}: deposit correct {tally[DEPOSIT]}/{sum(tally.values())}, "
            f"sent to bank transfer {tally[TRANSFER]}, predicted deposit anywhere {pred.count(DEPOSIT)}"
        )
        if missing:
            print("  Zero recall:", ", ".join(missing))
    folder = root / target
    train = json.loads((folder / "training.json").read_text())
    metrics = json.loads((folder / "metrics.json").read_text())
    if (
        train["rank"] != 32
        or not train["no_labels"]
        or not train["checkpoint"]
        or train["train_rows"] != len(ds.train)
        or train["checkpoint"] != metrics["checkpoint"]
    ):
        raise ValueError("Rank-32 short checkpoint does not match validation")
    return train["checkpoint"]


async def probe(checkpoint, rows, prompt, path):
    """Sample only the 171 training queries, caching results outside benchmark scores."""
    digest = fingerprint(rows)
    if path.exists():
        data = json.loads(path.read_text())
        if data["checkpoint"] != checkpoint or data["sha256"] != digest:
            raise ValueError("Existing diagnostic belongs to a different run")
        predictions = data["predictions"]
        print("Reusing cached diagnostic.")
    else:
        key = os.environ.get("LOOPER_API_KEY") or getpass("Looper API key (hidden): ")
        if not key.strip():
            raise SystemExit("Missing API key")
        client = ServiceClient.Config(
            project=PROJECT, display_name="bank77-deposit-audit", api_key=key.strip()
        )
        predictions = await evaluate(client, checkpoint, rows, prompt)
        if len(predictions) != len(rows):
            raise RuntimeError("Incomplete diagnostic")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x") as output:
            json.dump(
                {
                    "checkpoint": checkpoint,
                    "sha256": digest,
                    "predictions": predictions,
                },
                output,
            )
    tally = counts(rows, predictions)
    print(
        f"Training rows only: {tally[DEPOSIT]}/{len(rows)} correct, {tally[TRANSFER]} sent to bank transfer."
    )
    print("Most common outputs:", tally.most_common(5))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--probe-train",
        action="store_true",
        help="Use Looper sampling credits on the saved rank-32 short adapter",
    )
    parser.add_argument(
        "--cosine",
        action="store_true",
        help="Include and probe the two-pass short checkpoint",
    )
    args = parser.parse_args()
    ds = load()
    prompt = Prompt(ds.labels, no_labels=True)
    rows = [r for r in ds.train if r.label == DEPOSIT]
    if len(rows) != 171:
        raise SystemExit("Unexpected training split")
    audit_targets(rows, prompt)
    print(f"Verified {len(rows)} deposit training targets and masks.")
    checkpoint = validation(ds, RUNS / "validation", cosine=args.cosine)
    tag = "r32-cosine-short" if args.cosine else "r32-short"
    tokens = sum(len(prompt.query(r.text)) for r in rows)
    print(
        f"Probe plan: {len(rows)} queries, {tokens:,} prompt tokens, 0 optimizer steps."
    )
    if args.probe_train:
        asyncio.run(
            probe(
                checkpoint,
                rows,
                prompt,
                RUNS / "diagnostics" / f"{tag}-deposit.json",
            )
        )
    else:
        print("Local only. No Looper requests.")


if __name__ == "__main__":
    main()
