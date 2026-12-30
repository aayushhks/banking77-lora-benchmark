"""Plan, train and evaluate a single Goaly Looper experiment."""

import argparse
import asyncio
import json
import math
import os
from collections import deque
from collections.abc import AsyncIterator
from getpass import getpass
from itertools import batched
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from looper_sdk import (
    AdamW,
    CrossEntropy,
    Lora,
    SamplerConfig,
    SamplingParams,
    ServiceClient,
    StepResult,
    TrainingClient,
    TrainingConfig,
)

from .data import MODEL, Row, load
from .metrics import record
from .prompt import MAX_LEN, MAX_REPLY, Prompt

BATCH = 16
CONCURRENCY = 8
PROJECT = "banking77-lora-benchmark"


def batch_sizes(rows: list[Row], prompt: Prompt) -> list[int]:
    """Count all input and answer tokens in each ordered optimizer batch."""
    return [
        sum(len(prompt.query(r.text)) + len(prompt.answers[r.label]) for r in batch)
        for batch in batched(rows, BATCH)
    ]


def config(rank: int, largest: int) -> TrainingConfig:
    """Keep the optimizer and token budget fixed across ranks."""
    return TrainingConfig(
        model=MODEL,
        kind=Lora(rank=rank),
        tokens_per_step=max(MAX_LEN, largest),
        max_seq_len=MAX_LEN,
        optimizer=AdamW(learning_rate=1e-4, max_grad_norm=1.0),
    )


async def updates(
    trainer: TrainingClient, rows: list[Row], prompt: Prompt
) -> AsyncIterator[StepResult]:
    """Queue one batch ahead. Looper orders a single run by submission sequence."""
    pending = deque()
    for batch in batched(rows, BATCH):
        data = [prompt.example(r) for r in batch]
        backward = await trainer.forward_backward(data, CrossEntropy())
        update = await trainer.optim_step()
        pending.append((backward, update))
        if len(pending) == 2:
            backward, update = pending.popleft()
            await backward.result(timeout_s=600)
            yield await update.result(timeout_s=600)

    for backward, update in pending:
        await backward.result(timeout_s=600)
        yield await update.result(timeout_s=600)


async def train(
    client: ServiceClient.Config,
    rank: int,
    rows: list[Row],
    prompt: Prompt,
    folder: Path,
    sizes: list[int],
) -> str:
    """Train one pass, keeping a local record of the published checkpoint."""
    name = f"bank77-r{rank}-{uuid4().hex[:10]}"
    async with await client.build() as service:
        settings = config(rank, max(sizes))
        trainer = await service.create_training_client(settings, timeout_s=1200)
        seen = targets = measured_tokens = 0
        reported = True
        start = perf_counter()
        with (folder / "steps.jsonl").open("w") as log:
            async for step in updates(trainer, rows, prompt):
                if step.step != seen + 1 or step.weighted_targets <= 0:
                    raise RuntimeError(
                        f"Unexpected optimizer result at step {step.step}"
                    )
                loss = step.loss_sum / step.weighted_targets
                if not math.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss at step {step.step}")
                if step.num_tokens is None:
                    reported = False
                else:
                    measured_tokens += step.num_tokens
                seen += 1
                targets += step.weighted_targets
                entry = {
                    "step": step.step,
                    "loss": loss,
                    "metrics": dict(step.metrics),
                    "tokens": step.num_tokens,
                    "targets": step.weighted_targets,
                    "elapsed_seconds": perf_counter() - start,
                }
                print(json.dumps(entry), file=log, flush=True)
                print(f"Step {seen}/{len(sizes)}  loss {loss:.4f}", flush=True)
        if seen != len(sizes):
            raise RuntimeError("Incomplete training pass")
        seconds = perf_counter() - start
        saved = await (await trainer.save_state(name)).result(timeout_s=600)
        tokens = measured_tokens if reported else sum(sizes)
        metadata = {
            "checkpoint": name,
            "rank": rank,
            "train_seconds": seconds,
            "train_rows": len(rows),
            "train_tokens": tokens,
            "planned_tokens": sum(sizes),
            "token_source": "sdk" if reported else "local tokenizer",
            "target_tokens": targets,
            "tokens_per_second": tokens / seconds,
            "optimizer_steps": seen,
            "tokens_per_step": settings.tokens_per_step,
        }
        (folder / "training.json").write_text(json.dumps(metadata, indent=2) + "\n")
        print(f"Checkpoint {name} saved. Waiting for publication.", flush=True)
        await service.wait_checkpoint(saved.id, timeout_s=900)
    return name


async def evaluate(
    client: ServiceClient.Config, checkpoint: str, rows: list[Row], prompt: Prompt
) -> list[str]:
    """Decode greedily with bounded concurrency and preserve input order."""
    params = SamplingParams(
        max_tokens=MAX_REPLY, temperature=0, stop_token_ids=[prompt.end]
    )
    settings = SamplerConfig(
        checkpoint_name=checkpoint,
        max_seq_len=MAX_LEN,
        max_concurrent_sequences=CONCURRENCY,
    )
    predictions = []
    async with await client.build() as service:
        sampler = await service.create_sampling_client(settings, timeout_s=1200)
        try:

            async def predict(row):
                op = await sampler.sample(prompt.query(row.text), params=params)
                result = await op.result(timeout_s=300)
                return prompt.decode(result.sequences[0].token_ids)

            for batch in batched(rows, CONCURRENCY):
                predictions.extend(await asyncio.gather(*(predict(r) for r in batch)))
                print(f"Evaluated {len(predictions)}/{len(rows)}", flush=True)
        finally:
            await sampler.stop()
    return predictions


async def run(args: argparse.Namespace) -> None:
    """Validate the requested plan before opening any hosted session."""
    ds = load()
    prompt = Prompt(ds.labels)
    rank = {"base": 0, "r8": 8, "r32": 32}[args.variant]
    split = "smoke" if args.smoke else args.split
    folder = Path("runs") / split / args.variant
    rows = ds.validation[:8] if args.smoke else getattr(ds, split)
    train_rows = ds.train[: 2 * BATCH] if args.smoke else ds.train
    training = folder / "training.json"
    if rank and args.split == "test":
        training = Path("runs/validation") / args.variant / "training.json"
        if not training.exists():
            raise SystemExit(
                "First train this rank on the validation run. Test reuses its checkpoint."
            )
    meta = json.loads(training.read_text()) if rank and training.exists() else {}
    checkpoint = meta.get("checkpoint") if rank else f"base:{MODEL}"
    sizes = [] if checkpoint else batch_sizes(train_rows, prompt)
    if sizes:
        config(rank, max(sizes))
    n_train = len(train_rows) if sizes else 0
    train_tokens = sum(sizes)
    eval_tokens = sum(len(prompt.query(r.text)) for r in rows)
    print(f"{MODEL} | {args.variant} | {split} | {checkpoint or 'new adapter'}")
    print(
        f"{n_train} training examples ({train_tokens:,} tokens), {len(rows)} queries "
        f"({eval_tokens:,} prompt tokens, up to {MAX_REPLY} generated each)"
    )
    if sizes:
        print(f"{len(sizes)} updates, largest batch {max(sizes):,} tokens")
    if not args.execute:
        print("Plan only. No hosted requests.")
        return
    if (folder / "metrics.json").exists():
        raise SystemExit("Completed run found. Archive its directory before repeating.")
    key = os.environ.get("LOOPER_API_KEY") or getpass("Looper API key (hidden): ")
    if not key.strip():
        raise SystemExit("Missing API key")
    folder.mkdir(parents=True, exist_ok=True)
    client = ServiceClient.Config(
        project=PROJECT,
        display_name=f"bank77-{split}-{args.variant}",
        api_key=key.strip(),
    )
    if not checkpoint:
        checkpoint = await train(client, rank, train_rows, prompt, folder, sizes)
        meta = json.loads(training.read_text())
    start = perf_counter()
    predictions = await evaluate(client, checkpoint, rows, prompt)
    record(
        folder,
        rows,
        predictions,
        ds.labels,
        model=MODEL,
        split=split,
        variant=args.variant,
        checkpoint=checkpoint,
        train_seconds=meta.get("train_seconds"),
        train_rows=meta.get("train_rows", 0),
        train_tokens=meta.get("train_tokens", None if rank else 0),
        token_source=meta.get("token_source"),
        target_tokens=meta.get("target_tokens"),
        tokens_per_second=meta.get("tokens_per_second"),
        optimizer_steps=meta.get("optimizer_steps"),
        eval_prompt_tokens=eval_tokens,
        peak_gpu_memory_gib=None,
        eval_seconds=perf_counter() - start,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=["base", "r8", "r32"])
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--smoke",
        action="store_true",
        help="Use eight validation queries and at most two updates",
    )
    group.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Submit a hosted run that can consume credits",
    )
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
