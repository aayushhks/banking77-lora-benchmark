"""Check the follow-up recipe without any hosted requests."""

import io
import itertools
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from benchmark import looper as l
from benchmark.metrics import DEPOSIT, TRANSFER, intent_diagnostics


class RecipeTests(unittest.IsolatedAsyncioTestCase):
    def test_epoch_boundaries(self):
        rows = [l.Row(str(i), DEPOSIT) for i in range(9199)]
        plan = list(l.batches(rows, True))
        self.assertEqual(len(plan), 1150)
        self.assertEqual([len(plan[i]) for i in (574, 1149)], [15, 15])
        self.assertEqual(plan[:575], list(l.batches(rows, False)))
        self.assertEqual(plan, list(l.batches(rows, True)))
        self.assertNotEqual(plan[:575], plan[575:])
        self.assertCountEqual([row for b in plan[575:] for row in b], rows)
        self.assertEqual(rows[0].text, "0")

    def test_shared_capacity_and_schedule(self):
        for largest in [1049, 7257]:
            cfg = l.config(32, largest, cosine=True)
            self.assertEqual(cfg.tokens_per_step, 7257)
            self.assertEqual(cfg.optimizer.learning_rate, 2e-4)
        rates = [l.cosine_rate(i, 1150) for i in range(1150)]
        self.assertEqual(rates[0], 2e-4)
        self.assertAlmostEqual(rates[575], 1e-4)
        self.assertTrue(all(a > b for a, b in itertools.pairwise(rates)))
        self.assertTrue(0 < rates[-1] < 1e-9)

    async def test_training_and_checkpoint(self):
        client = AsyncMock()
        service = client.build.return_value.__aenter__.return_value
        trainer = service.create_training_client.return_value
        trainer.optim_step.return_value.result.side_effect = [
            SimpleNamespace(
                step=i, weighted_targets=3, loss_sum=1, metrics={}, num_tokens=10
            )
            for i in range(1, 5)
        ]
        rows = [l.Row("sample", DEPOSIT)] * 17
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            name = await l.train(
                client, 32, rows, Mock(no_labels=True), root, [10] * 4, cosine=True
            )
            meta = json.loads((root / "training.json").read_text())
            steps = [
                json.loads(x) for x in (root / "steps.jsonl").read_text().splitlines()
            ]
        self.assertTrue(name.startswith("bank77-r32-cosine-short-"))
        self.assertEqual(meta["examples_seen"], 34)
        self.assertEqual(meta["train_rows"], 17)
        self.assertEqual(meta["train_tokens"], 40)
        self.assertEqual(meta["recipe"], l.recipe(True))
        self.assertEqual(
            [len(c.args[0]) for c in trainer.forward_backward.await_args_list],
            [16, 1, 16, 1],
        )
        expected = [l.cosine_rate(i, 4) for i in range(4)]
        self.assertEqual(
            [c.kwargs for c in trainer.optim_step.await_args_list],
            [{"learning_rate": x} for x in expected],
        )
        self.assertEqual([s["requested_lr"] for s in steps], expected)

    async def test_reject_one_pass_checkpoint(self):
        ds = SimpleNamespace(
            labels=[DEPOSIT], train=[l.Row("example", DEPOSIT)], validation=[], test=[]
        )
        args = SimpleNamespace(
            variant="r32",
            smoke=False,
            no_labels=True,
            cosine=True,
            split="validation",
            execute=False,
        )
        with (
            TemporaryDirectory() as tmp,
            patch.object(l, "RUNS", Path(tmp)),
            patch.object(l, "Prompt"),
            patch.object(l, "load", return_value=ds),
            patch.object(l.ServiceClient.Config, "build") as build,
        ):
            folder = Path(tmp) / "validation" / "r32-cosine-short"
            folder.mkdir(parents=True)
            meta = {
                "checkpoint": "old",
                "rank": 32,
                "no_labels": True,
                "train_rows": 1,
                "optimizer_steps": 2,
            }
            path = folder / "training.json"
            path.write_text(json.dumps(meta))
            with self.assertRaisesRegex(SystemExit, "metadata"):
                await l.run(args)
            path.write_text(
                json.dumps(dict(meta, recipe=l.recipe(True), optimizer_steps=1))
            )
            with self.assertRaisesRegex(SystemExit, "metadata"):
                await l.run(args)
            path.write_text(json.dumps(dict(meta, recipe=l.recipe(True))))
            output = io.StringIO()
            with redirect_stdout(output):
                await l.run(args)
            self.assertIn("0 training examples", output.getvalue())
            build.assert_not_called()

    def test_report_counts_both_directions(self):
        result = intent_diagnostics(
            [DEPOSIT, DEPOSIT, TRANSFER, "other"], [TRANSFER, DEPOSIT, DEPOSIT, DEPOSIT]
        )
        self.assertEqual(result["zero_recall_intents"], sorted(["other", TRANSFER]))
        self.assertEqual(result["deposit"]["precision"], 1 / 3)
        self.assertEqual(result["deposit"]["recall"], 0.5)
        self.assertEqual(result["deposit"]["as_bank_transfer"], 1)
        self.assertEqual(result["deposit"]["bank_transfer_as_deposit"], 1)
        missed = intent_diagnostics([DEPOSIT], [TRANSFER])
        self.assertIsNone(missed["deposit"]["precision"])
        self.assertEqual(missed["deposit"]["recall"], 0)
