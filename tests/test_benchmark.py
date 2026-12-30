"""Regression checks for data separation, model inputs and hosted client handling."""

import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from benchmark.data import Row, key, load
from benchmark.looper import config, evaluate, run, train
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

    def test_same_setup(self):
        self.assertEqual(config(8).optimizer, config(32).optimizer)
        self.assertEqual(config(8).tokens_per_step, config(32).tokens_per_step)
        self.assertEqual((config(8).kind.rank, config(32).kind.rank), (8, 32))


class ClientTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.service = AsyncMock()
        self.client = AsyncMock()
        self.client.build.return_value.__aenter__.return_value = self.service
        self.rows = [Row("text", "label")]
        self.prompt = MagicMock(end=1)

    async def test_sampling_cleanup(self):
        sampler = self.service.create_sampling_client.return_value
        sampler.sample.side_effect = TimeoutError
        with self.assertRaises(TimeoutError):
            await evaluate(self.client, "name", self.rows, self.prompt)
        sampler.stop.assert_awaited_once()

    async def test_save_before_evaluation(self):
        trainer = self.service.create_training_client.return_value
        trainer.optim_step.return_value.result.return_value = SimpleNamespace(
            step=1, loss_sum=1, weighted_targets=2, metrics={}
        )
        trainer.save_state.return_value.result.return_value = SimpleNamespace(id="id")
        with TemporaryDirectory() as folder:
            name = await train(self.client, 8, self.rows, self.prompt, Path(folder))
            self.assertIn(name, (Path(folder) / "training.json").read_text())
        self.service.wait_checkpoint.assert_awaited_once()

    async def test_dry_run_never_connects(self):
        args = SimpleNamespace(
            variant="r8", split="validation", smoke=True, execute=False
        )
        with patch("benchmark.looper.ServiceClient.Config.build") as build:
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
