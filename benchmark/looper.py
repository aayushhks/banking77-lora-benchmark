"""Plan, train and evaluate a single Goaly Looper experiment."""

import argparse
import asyncio
import json
import math
import os
import random
from collections import deque
from collections.abc import AsyncIterator, Iterator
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
RUNS = Path("runs")
FULL_STEP_CAPACITY = 7218  # Match the measured capacity of the full-list runs.


COSINE_CAPACITY = 7257
COSINE_PEAK = 2e-4
SECOND_PASS_SEED = 43


def recipe(cosine: bool) -> dict:
    """Identify the recipe independently of the checkpoint name."""
    return {
        "epochs": 2 if cosine else 1,
        "schedule": "cosine" if cosine else "constant",
        "peak_lr": COSINE_PEAK if cosine else 1e-4,
        "second_pass_seed": SECOND_PASS_SEED if cosine else None,
    }


def batches(rows: list[Row], cosine: bool) -> Iterator[tuple[Row, ...]]:
    """Preserve the first pass and keep the last partial batch of each epoch."""
    yield from batched(rows, BATCH)
    if cosine:
        shuffled = rows.copy()
        random.Random(SECOND_PASS_SEED).shuffle(shuffled)
        yield from batched(shuffled, BATCH)


def cosine_rate(index: int, total: int) -> float:
    """Decay from the peak toward zero across both epochs, starting at index zero."""
    return COSINE_PEAK * (1 + math.cos(math.pi * index / total)) / 2


def batch_sizes(rows: list[Row], prompt: Prompt, *, cosine: bool = False) -> list[int]:
    """Count all input and answer tokens in each ordered optimizer batch."""
    return [
        sum(len(prompt.query(r.text)) + len(prompt.answers[r.label]) for r in batch)
        for batch in batches(rows, cosine)
    ]


def capacity(sizes: list[int], no_labels: bool) -> int:
    """Avoid changing the configured training capacity in the prompt comparison."""
    if no_labels:
        return max(FULL_STEP_CAPACITY, max(sizes))
    return max(sizes)


def config(rank: int, largest: int, *, cosine: bool = False) -> TrainingConfig:
    """Keep the optimizer and token budget fixed across ranks."""
    return TrainingConfig(
        model=MODEL,
        kind=Lora(rank=rank),
        tokens_per_step=max(COSINE_CAPACITY if cosine else MAX_LEN, largest),
        max_seq_len=MAX_LEN,
        optimizer=AdamW(
            learning_rate=COSINE_PEAK if cosine else 1e-4, max_grad_norm=1.0
        ),
    )


async def updates(
    trainer: TrainingClient, rows: list[Row], prompt: Prompt, *, cosine: bool = False
) -> AsyncIterator[StepResult]:
    """Queue one batch ahead. Looper orders a single run by submission sequence."""
    pending = deque()
    total = 2 * math.ceil(len(rows) / BATCH)
    for index, batch in enumerate(batches(rows, cosine)):
        data = [prompt.example(r) for r in batch]
        backward = await trainer.forward_backward(data, CrossEntropy())
        if cosine:
            update = await trainer.optim_step(learning_rate=cosine_rate(index, total))
        else:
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
    *,
    cosine: bool = False,
) -> str:
    """Train the requested recipe, keeping a local record of the published checkpoint."""
    suffix = ("-cosine" if cosine else "") + ("-short" if prompt.no_labels else "")
    name = f"bank77-r{rank}{suffix}-{uuid4().hex[:10]}"
    async with await client.build() as service:
        settings = config(rank, capacity(sizes, prompt.no_labels), cosine=cosine)
        trainer = await service.create_training_client(settings, timeout_s=1200)
        seen = targets = measured_tokens = 0
        reported = True
        start = perf_counter()
        with (folder / "steps.jsonl").open("w") as log:
            async for step in updates(trainer, rows, prompt, cosine=cosine):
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
                    "requested_lr": cosine_rate(seen - 1, len(sizes))
                    if cosine
                    else 1e-4,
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
            "recipe": recipe(cosine),
            "examples_seen": len(rows) * (2 if cosine else 1),
            "no_labels": prompt.no_labels,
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
    cosine = getattr(args, "cosine", False)
    if cosine and (args.variant != "r32" or args.smoke):
        raise SystemExit("--cosine requires r32 and cannot be combined with --smoke.")
    ds = load()
    if args.no_labels and args.variant == "base":
        raise SystemExit("--no-labels requires a trained rank (r8 or r32).")
    prompt = Prompt(ds.labels, no_labels=args.no_labels)
    tag = (
        args.variant
        + ("-cosine" if cosine else "")
        + ("-short" if args.no_labels else "")
    )
    rank = {"base": 0, "r8": 8, "r32": 32}[args.variant]
    split = "smoke" if args.smoke else args.split
    folder = RUNS / split / tag
    rows = ds.validation[:8] if args.smoke else getattr(ds, split)
    train_rows = ds.train[: 2 * BATCH] if args.smoke else ds.train
    training = folder / "training.json"
    if rank and args.split == "test":
        training = RUNS / "validation" / tag / "training.json"
        if not training.exists():
            raise SystemExit(
                "First train this rank on the validation run. Test reuses its checkpoint."
            )
    meta = json.loads(training.read_text()) if rank and training.exists() else {}
    if (
        rank
        and training.exists()
        and (
            not meta.get("checkpoint")
            or meta.get("rank") != rank
            or meta.get("recipe", recipe(False)) != recipe(cosine)
            or (
                cosine
                and meta.get("optimizer_steps")
                != 2 * math.ceil(len(train_rows) / BATCH)
            )
            or meta.get("no_labels", False) != args.no_labels
            or meta.get("train_rows") != len(train_rows)
        )
    ):
        raise SystemExit(
            f"Checkpoint metadata does not match the request in {training}"
        )
    checkpoint = meta.get("checkpoint") if rank else f"base:{MODEL}"
    sizes = [] if checkpoint else batch_sizes(train_rows, prompt, cosine=cosine)
    if sizes:
        settings = config(rank, capacity(sizes, args.no_labels), cosine=cosine)
    n_train = len(train_rows) * (2 if cosine else 1) if sizes else 0
    train_tokens = sum(sizes)
    eval_tokens = sum(len(prompt.query(r.text)) for r in rows)
    print(f"{MODEL} | {tag} | {split} | {checkpoint or 'new adapter'}")
    print(
        f"{n_train} training examples ({train_tokens:,} tokens), {len(rows)} queries "
        f"({eval_tokens:,} prompt tokens, up to {MAX_REPLY} generated each)"
    )
    if sizes and cosine:
        print(
            f"2 passes over {len(train_rows):,} rows, cosine decay from {COSINE_PEAK:g}"
        )
    if sizes:
        print(
            f"{len(sizes)} updates, largest batch {max(sizes):,} tokens, "
            f"capacity {settings.tokens_per_step:,} tokens/step"
        )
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
        display_name=f"bank77-{split}-{tag}",
        api_key=key.strip(),
    )
    if not checkpoint:
        checkpoint = await train(
            client, rank, train_rows, prompt, folder, sizes, cosine=cosine
        )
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
        variant=tag,
        no_labels=args.no_labels,
        checkpoint=checkpoint,
        recipe=meta.get("recipe", recipe(False)) if rank else None,
        examples_seen=meta.get("examples_seen", meta.get("train_rows", 0)),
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
    parser.add_argument(
        "--no-labels",
        action="store_true",
        help="Omit the list from training and evaluation prompts. Keep supervised answers.",
    )
    parser.add_argument(
        "--cosine",
        action="store_true",
        help="Use the separate two-pass rank-32 recipe with cosine decay from 2e-4.",
    )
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
