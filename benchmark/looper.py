"""Plan, train and evaluate a single Goaly Looper experiment."""

import argparse
import asyncio
import json
import os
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
    TrainingConfig,
)

from .data import MODEL, Row, load
from .metrics import record
from .prompt import MAX_LEN, MAX_REPLY, Prompt

BATCH = 16
CONCURRENCY = 8
PROJECT = "banking77-lora-benchmark"


def config(rank: int) -> TrainingConfig:
    """Keep the optimizer and token budget fixed across ranks."""
    return TrainingConfig(
        model=MODEL,
        kind=Lora(rank=rank),
        tokens_per_step=BATCH * MAX_LEN,
        max_seq_len=MAX_LEN,
        optimizer=AdamW(learning_rate=1e-4, max_grad_norm=1.0),
    )


async def train(
    client: ServiceClient.Config,
    rank: int,
    rows: list[Row],
    prompt: Prompt,
    folder: Path,
) -> str:
    """Train one pass, keeping a local record of the published checkpoint."""
    name = f"bank77-r{rank}-{uuid4().hex[:10]}"
    async with await client.build() as service:
        trainer = await service.create_training_client(config(rank), timeout_s=1200)
        start = perf_counter()
        with (folder / "steps.jsonl").open("w") as log:
            for batch in batched(rows, BATCH):
                data = [prompt.example(r) for r in batch]
                op = await trainer.forward_backward(data, CrossEntropy())
                await op.result(timeout_s=600)
                step = await (await trainer.optim_step()).result(timeout_s=600)
                loss = step.loss_sum / step.weighted_targets
                print(
                    json.dumps(
                        {"step": step.step, "loss": loss, "metrics": dict(step.metrics)}
                    ),
                    file=log,
                    flush=True,
                )
                print(f"Step {step.step}  loss {loss:.4f}", flush=True)
        seconds = perf_counter() - start
        saved = await (await trainer.save_state(name)).result(timeout_s=600)
        metadata = {
            "checkpoint": name,
            "rank": rank,
            "train_seconds": seconds,
            "train_rows": len(rows),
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
    train_rows = ds.train[:BATCH] if args.smoke else ds.train
    training = folder / "training.json"
    if rank and args.split == "test":
        training = Path("runs/validation") / args.variant / "training.json"
        if not training.exists():
            raise SystemExit(
                "First train this rank on the validation run. Test reuses its checkpoint."
            )
    meta = json.loads(training.read_text()) if rank and training.exists() else {}
    checkpoint = meta.get("checkpoint") if rank else f"base:{MODEL}"
    if rank:
        config(rank)
    n_train = 0 if checkpoint else len(train_rows)
    train_tokens = sum(
        len(prompt.query(r.text)) + len(prompt.answers[r.label])
        for r in train_rows[:n_train]
    )
    eval_tokens = sum(len(prompt.query(r.text)) for r in rows)
    print(f"{MODEL} | {args.variant} | {split} | {checkpoint or 'new adapter'}")
    print(
        f"{n_train} training examples ({train_tokens:,} tokens), {len(rows)} queries "
        f"({eval_tokens:,} prompt tokens, up to {MAX_REPLY} generated each)"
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
        display_name=f"bank77-{split}-{args.variant}",
        api_key=key.strip(),
    )
    if not checkpoint:
        checkpoint = await train(client, rank, train_rows, prompt, folder)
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
        help="Use eight validation queries and at most one update",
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
