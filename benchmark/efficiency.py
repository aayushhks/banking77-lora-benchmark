"""Compare serial and queued rank-32 updates on the same 20 Banking77 batches.

Run python -m benchmark.efficiency to plan or inspect results. Add --execute
serial or --execute queued to buy one training run. No checkpoints or sampling.
Use --charges SERIAL_USD QUEUED_USD to compare actual training-only charges.
"""

import argparse
import asyncio
import hashlib
import json
import math
import os
from collections.abc import AsyncIterator
from getpass import getpass
from itertools import batched
from pathlib import Path
from time import perf_counter

from looper_sdk import CrossEntropy, ServiceClient, StepResult, TrainingClient

from .data import MODEL, Row, load
from .looper import BATCH, PROJECT, batch_sizes, config, updates
from .prompt import Prompt

STEPS = 20
WARMUP = 2
RANK = 32
ROOT = Path("runs/efficiency/r32")


async def serial(
    trainer: TrainingClient, rows: list[Row], prompt: Prompt
) -> AsyncIterator[StepResult]:
    """Reproduce the original blocking loop with the same capacity as queued."""
    for batch in batched(rows, BATCH):
        op = await trainer.forward_backward(
            [prompt.example(row) for row in batch], CrossEntropy()
        )
        await op.result(timeout_s=600)
        yield await (await trainer.optim_step()).result(timeout_s=600)


async def measure(trainer, mode, rows, prompt, sizes, folder):
    """Time all results from submission through completion, excluding provisioning."""
    stream = {"serial": serial, "queued": updates}[mode]
    records = []
    with (folder / "steps.jsonl").open("x") as log:
        start = perf_counter()
        async for result in stream(trainer, rows, prompt):
            elapsed = perf_counter() - start
            n = len(records) + 1
            if n > STEPS or result.step != n or not result.weighted_targets > 0:
                raise RuntimeError(f"Invalid optimizer result at step {n}")
            loss = result.loss_sum / result.weighted_targets
            if not math.isfinite(loss):
                raise RuntimeError(f"Invalid loss at step {n}")
            if result.num_tokens is not None and result.num_tokens != sizes[n - 1]:
                raise RuntimeError(f"SDK token count differs from plan at step {n}")
            entry = {
                "step": n,
                "seconds": elapsed,
                "loss": loss,
                "targets": result.weighted_targets,
                "tokens": sizes[n - 1],
                "sdk_tokens": result.num_tokens,
            }
            records.append(entry)
            print(json.dumps(entry), file=log, flush=True)
            print(
                f"{mode} {n}/{STEPS}  loss {loss:.5f}  elapsed {elapsed:.2f}s",
                flush=True,
            )
    if len(records) != STEPS:
        raise RuntimeError("Incomplete pilot")
    seconds = records[-1]["seconds"]
    warm = seconds - records[WARMUP - 1]["seconds"]
    return {
        "seconds": seconds,
        "tokens_per_second": sum(sizes) / seconds,
        "warm_tokens_per_second": sum(sizes[WARMUP:]) / warm,
        "sdk_counts_complete": all(r["sdk_tokens"] is not None for r in records),
        "targets": [r["targets"] for r in records],
        "mean_loss": sum(r["loss"] * r["targets"] for r in records)
        / sum(r["targets"] for r in records),
        "final_loss": records[-1]["loss"],
    }


async def execute(mode, plan, rows, prompt, settings):
    """Start exactly one isolated trainer. Refuse to overwrite partial runs."""
    folder = ROOT / mode
    if folder.exists():
        raise SystemExit(
            f"{folder} already exists. Check usage and archive it before retrying."
        )
    key = os.environ.get("LOOPER_API_KEY") or getpass("Looper API key (hidden): ")
    if not key.strip():
        raise SystemExit("Missing API key")
    client = ServiceClient.Config(
        project=PROJECT, display_name=f"bank77-pilot-r32-{mode}", api_key=key.strip()
    )
    folder.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    async with await client.build() as service:
        trainer = await service.create_training_client(settings, timeout_s=1200)
        setup = perf_counter() - start
        run_id = str(trainer.run_id)
        (folder / "run.json").write_text(
            json.dumps({"run_id": run_id, "mode": mode, "plan": plan}, indent=2) + "\n"
        )
        result = await measure(trainer, mode, rows, prompt, plan["sizes"], folder)
    result.update(
        plan=plan,
        mode=mode,
        run_id=run_id,
        setup_seconds=setup,
        wall_seconds=perf_counter() - start,
    )
    (folder / "summary.json").write_text(json.dumps(result, indent=2) + "\n")


def report(plan, charges=None):
    """Compare matched pilot runs and extrapolate only the training loop."""
    results = {}
    for mode in ("serial", "queued"):
        path = ROOT / mode / "summary.json"
        if not path.exists():
            continue
        r = json.loads(path.read_text())
        if r["plan"] != plan or r["mode"] != mode:
            raise SystemExit(f"Workload mismatch in {path}")
        results[mode] = r
        estimate = (
            r["seconds"]
            + (plan["full_tokens"] - sum(plan["sizes"])) / r["warm_tokens_per_second"]
        )
        print(
            f"{mode}: {r['seconds']:.2f}s training, {r['wall_seconds']:.2f}s total, "
            f"{r['tokens_per_second']:.1f} tok/s, {r['warm_tokens_per_second']:.1f} tok/s after warmup, "
            f"weighted loss {r['mean_loss']:.5f}, final loss {r['final_loss']:.5f}. "
            f"Estimated full r32 training only: {estimate / 60:.1f} min."
        )
    if len(results) < 2:
        if charges is not None:
            raise SystemExit("Both runs are required to compare charges.")
        return
    a, b = results["serial"], results["queued"]
    if a["targets"] != b["targets"]:
        raise SystemExit("Different supervised token counts. Comparison skipped.")
    print(
        f"Queued speedup: {a['seconds'] / b['seconds']:.3f}x overall, "
        f"{b['warm_tokens_per_second'] / a['warm_tokens_per_second']:.3f}x after {WARMUP} steps. "
        "One pair is indicative only."
    )
    if charges is not None:
        for mode, usd in zip(results, charges, strict=True):
            print(
                f"{mode}: ${usd:.4f} training, ${usd * 1e6 / sum(plan['sizes']):.4f} per million input + answer tokens."
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--execute",
        choices=("serial", "queued"),
        help="Spend credits on ONE 20-step run",
    )
    group.add_argument(
        "--charges", type=float, nargs=2, metavar=("SERIAL_USD", "QUEUED_USD")
    )
    args = parser.parse_args()
    if args.charges and not all(math.isfinite(x) and x >= 0 for x in args.charges):
        parser.error("Provide two finite, nonnegative training charges.")
    ds = load()
    prompt = Prompt(ds.labels)
    rows = ds.train[: STEPS * BATCH]
    full = batch_sizes(ds.train, prompt)
    if (len(full), sum(full), max(full)) != (575, 4075002, 7218) or len(
        rows
    ) != STEPS * BATCH:
        raise SystemExit(
            "Unexpected Banking77 workload. Check data, tokenizer and batch size."
        )
    settings = config(RANK, max(full))
    digest = hashlib.sha256()
    for row in rows:
        example = prompt.example(row)
        digest.update(
            json.dumps([list(example.tokens), list(example.weights)]).encode()
        )
    plan = {
        "model": MODEL,
        "rank": RANK,
        "batch": BATCH,
        "sizes": full[:STEPS],
        "full_tokens": sum(full),
        "settings": repr(settings),
        "input_sha256": digest.hexdigest(),
    }
    total = sum(plan["sizes"])
    print(
        f"{MODEL} | r{RANK} | {STEPS} steps x {BATCH} = {len(rows)} rows per mode | "
        f"{total:,} tokens per mode, {2 * total:,} for both | capacity {settings.tokens_per_step:,} tokens/step"
    )
    if args.execute:
        report(plan)
        asyncio.run(execute(args.execute, plan, rows, prompt, settings))
    else:
        print("Local only. No hosted requests.")
    report(plan, args.charges)


if __name__ == "__main__":
    main()
