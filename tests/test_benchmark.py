"""Regression checks for data separation, model inputs and hosted client handling."""

import json
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from benchmark.data import Row, key, load
from benchmark.looper import batch_sizes, config, evaluate, run, train, updates
from benchmark.metrics import score
from benchmark.prompt import MAX_LEN, MAX_REPLY, Prompt


class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds = load()
        cls.prompt = Prompt(cls.ds.labels)

    def test_disjoint(self):
        groups = [{key(r.text) for r in rows} for rows in self.ds[1:]]
        for i, group in enumerate(groups):
            for other in groups[i + 1 :]:
                self.assertTrue(group.isdisjoint(other))

    def test_balanced_and_repeatable(self):
        self.assertEqual(self.ds, load())
        self.assertEqual(len(self.ds.train), 9199)
        self.assertEqual(len(self.ds.test), 3080)
        self.assertEqual(
            Counter(r.label for r in self.ds.validation),
            dict.fromkeys(self.ds.labels, 10),
        )

    def test_answer_mask(self):
        for label in self.ds.labels:
            row = Row("Where is my card?", label)
            datum = self.prompt.example(row)
            prefix = self.prompt.query(row.text)
            self.assertEqual(list(datum.tokens[: len(prefix)]), prefix)
            self.assertEqual(sum(datum.weights[: len(prefix)]), 0)
            self.assertEqual(sum(datum.weights), len(datum.tokens) - len(prefix))
            self.assertEqual(self.prompt.decode(datum.tokens[len(prefix) :]), label)
            self.assertEqual(datum.tokens[-1], self.prompt.end)

    def test_context(self):
        for rows in self.ds[1:]:
            for row in rows:
                self.assertLessEqual(
                    len(self.prompt.query(row.text)) + MAX_REPLY, MAX_LEN
                )

    def test_invalid_prediction(self):
        result = score([Row("x", "a"), Row("y", "b")], ["a", "b."], ["a", "b"])
        self.assertEqual(
            (result["accuracy"], result["macro_f1"], result["invalid"]), (0.5, 0.5, 1)
        )

    def test_full_workload(self):
        sizes = batch_sizes(self.ds.train, self.prompt)
        self.assertEqual((len(sizes), sum(sizes), max(sizes)), (575, 4075002, 7218))
        self.assertEqual(
            sum(len(self.prompt.query(r.text)) for r in self.ds.validation), 336476
        )
        self.assertEqual(config(8, max(sizes)).tokens_per_step, 7218)

    def test_same_setup(self):
        self.assertEqual(config(8, 7218).optimizer, config(32, 7218).optimizer)
        self.assertEqual(
            config(8, 7218).tokens_per_step, config(32, 7218).tokens_per_step
        )
        self.assertEqual(
            (config(8, 7218).kind.rank, config(32, 7218).kind.rank), (8, 32)
        )


class ClientTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.service = AsyncMock()
        self.client = AsyncMock()
        self.client.build.return_value.__aenter__.return_value = self.service
        self.rows = [Row("text", "label")]
        self.prompt = MagicMock(end=1, no_labels=False)

    async def test_sampling_cleanup(self):
        sampler = self.service.create_sampling_client.return_value
        sampler.sample.side_effect = TimeoutError
        with self.assertRaises(TimeoutError):
            await evaluate(self.client, "name", self.rows, self.prompt)
        sampler.stop.assert_awaited_once()

    async def test_save_before_evaluation(self):
        trainer = self.service.create_training_client.return_value
        trainer.optim_step.return_value.result.return_value = SimpleNamespace(
            step=1, loss_sum=1, weighted_targets=2, metrics={}, num_tokens=5
        )
        trainer.save_state.return_value.result.return_value = SimpleNamespace(id="id")
        with TemporaryDirectory() as folder:
            name = await train(
                self.client, 8, self.rows, self.prompt, Path(folder), [5]
            )
            metadata = json.loads((Path(folder) / "training.json").read_text())
            self.assertEqual(name, metadata["checkpoint"])
            self.assertEqual(metadata["token_source"], "sdk")
            self.assertEqual(metadata["train_tokens"], 5)
            self.assertEqual(metadata["target_tokens"], 2)
            self.assertGreater(metadata["tokens_per_second"], 0)
        self.service.wait_checkpoint.assert_awaited_once()

    async def test_ordered_lookahead(self):
        trainer = AsyncMock()
        passes = [AsyncMock() for _ in range(3)]
        steps = [AsyncMock() for _ in range(3)]
        for i, step in enumerate(steps, 1):
            step.result.return_value = i
        trainer.forward_backward.side_effect = passes
        trainer.optim_step.side_effect = steps
        stream = updates(trainer, self.rows * 33, self.prompt)
        self.assertEqual(await anext(stream), 1)
        self.assertEqual(trainer.optim_step.await_count, 2)
        self.assertEqual([step async for step in stream], [2, 3])
        self.assertEqual(
            [call[0] for call in trainer.method_calls],
            ["forward_backward", "optim_step"] * 3,
        )
        trainer.optim_step.assert_awaited_with()
        for i, call in enumerate(trainer.forward_backward.await_args_list):
            self.assertNotIn("after", call.kwargs)
            self.assertEqual(len(call.args[0]), [16, 16, 1][i])
            self.assertNotIn("after", trainer.optim_step.await_args_list[i].kwargs)
            passes[i].result.assert_awaited_once()
            steps[i].result.assert_awaited_once()

    async def test_failure_prevents_checkpoint(self):
        trainer = self.service.create_training_client.return_value
        trainer.forward_backward.return_value.result.side_effect = TimeoutError
        with TemporaryDirectory() as folder, self.assertRaises(TimeoutError):
            await train(self.client, 8, self.rows, self.prompt, Path(folder), [5])
        trainer.save_state.assert_not_awaited()

    async def test_missing_sdk_token_count(self):
        trainer = self.service.create_training_client.return_value
        trainer.optim_step.return_value.result.return_value = SimpleNamespace(
            step=1, loss_sum=1, weighted_targets=2, metrics={}, num_tokens=None
        )
        with TemporaryDirectory() as folder:
            await train(self.client, 8, self.rows, self.prompt, Path(folder), [5])
            metadata = json.loads((Path(folder) / "training.json").read_text())
            self.assertEqual(metadata["token_source"], "local tokenizer")

    async def test_dry_run_never_connects(self):
        args = SimpleNamespace(
            variant="r8", split="validation", smoke=True, execute=False, no_labels=False
        )
        with (
            TemporaryDirectory() as tmp,
            patch("benchmark.looper.RUNS", Path(tmp)),
            patch("benchmark.looper.ServiceClient.Config.build") as build,
        ):
            await run(args)
            build.assert_not_called()


class ComparisonTests(unittest.TestCase):
    def test_one_win_one_loss(self):
        from benchmark.paired import paired

        rows = [Row("one", "a"), Row("two", "a")]
        summary, changes = paired(rows, ["a", "b"], ["b", "a"])
        self.assertEqual(summary["delta_pp"], 0)
        self.assertEqual(summary["fixed"], 1)
        self.assertEqual(summary["regressed"], 1)
        self.assertLess(summary["low"], 0)
        self.assertGreater(summary["high"], 0)
        self.assertEqual([c["index"] for c in changes], [0, 1])

    def test_incomplete_run_rejected(self):
        from benchmark.paired import read_predictions

        with TemporaryDirectory() as folder:
            path = Path(folder) / "predictions.jsonl"
            path.write_text("")
            with self.assertRaises(ValueError):
                read_predictions(path, [Row("one", "a")])
