"""Protect the comparison between full and shortened Banking77 prompts."""

import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from benchmark import looper
from benchmark.compare import prompt_verdict
from benchmark.data import load
from benchmark.prompt import Prompt


class ShortPromptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds = load()
        cls.full = Prompt(cls.ds.labels)
        cls.short = Prompt(cls.ds.labels, no_labels=True)

    def test_targets_unchanged(self):
        self.assertEqual(self.full.answers, self.short.answers)
        self.assertEqual(self.full.suffix, self.short.suffix)
        self.assertEqual(
            sum(len(self.short.answers[row.label]) for row in self.ds.train), 47609
        )
        for label in self.ds.labels:
            row = next(r for r in self.ds.train if r.label == label)
            ids = self.short.query(row.text)
            datum = self.short.example(row)
            self.assertEqual(list(datum.tokens), ids + self.full.answers[label])
            self.assertEqual(
                list(datum.weights),
                [0] * len(ids) + [1] * len(self.full.answers[label]),
            )

    def test_prompt_text(self):
        full = self.full.decode(self.full.prefix)
        short = self.short.decode(self.short.prefix)
        self.assertIn("\n".join(self.ds.labels), full)
        self.assertEqual(
            short,
            full.replace(" from this list", "").replace("\n".join(self.ds.labels), ""),
        )

    def test_workload_and_capacity(self):
        sizes = looper.batch_sizes(self.ds.train, self.short)
        self.assertEqual((len(sizes), sum(sizes), max(sizes)), (575, 505790, 1010))
        self.assertEqual(looper.capacity(sizes, True), 7218)
        for rows, total in [(self.ds.validation, 37716), (self.ds.test, 149659)]:
            self.assertEqual(sum(len(self.short.query(r.text)) for r in rows), total)

    def test_margin(self):
        self.assertEqual(prompt_verdict(-0.99, 0.5), "passes")
        self.assertEqual(prompt_verdict(-1, 0.5), "inconclusive")
        self.assertEqual(prompt_verdict(-2, -1.01), "loss exceeds margin")


class CheckpointTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds = load()
        cls.prompts = {
            short: Prompt(cls.ds.labels, no_labels=short) for short in (True, False)
        }

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(looper, "RUNS", self.root))
        self.enterContext(patch.object(looper, "load", return_value=self.ds))
        self.enterContext(
            patch.object(
                looper,
                "Prompt",
                side_effect=lambda labels, no_labels: self.prompts[no_labels],
            )
        )
        self.enterContext(patch.dict("os.environ", {"LOOPER_API_KEY": "offline"}))
        self.train = self.enterContext(
            patch.object(
                looper, "train", side_effect=AssertionError("Unexpected training")
            )
        )
        self.evaluate = self.enterContext(
            patch.object(
                looper, "evaluate", return_value=[r.label for r in self.ds.test]
            )
        )
        self.enterContext(redirect_stdout(io.StringIO()))
        self.args = SimpleNamespace(
            variant="r8", no_labels=True, split="test", execute=True, smoke=False
        )
        self.meta = {
            "rank": 8,
            "train_rows": 9199,
            "checkpoint": "original",
            "train_tokens": 4075002,
        }
        self.save("r8", self.meta)

    def save(self, tag, metadata):
        target = self.root / "validation" / tag / "training.json"
        target.parent.mkdir(parents=True)
        target.write_text(json.dumps(metadata))

    async def test_missing_short_never_uses_full(self):
        with self.assertRaises(SystemExit):
            await looper.run(self.args)
        self.evaluate.assert_not_called()

    async def test_reject_copied_checkpoint(self):
        self.save("r8-short", self.meta)
        with self.assertRaisesRegex(SystemExit, "metadata"):
            await looper.run(self.args)
        self.evaluate.assert_not_called()

    async def test_cached_test_runs_stay_separate(self):
        self.save(
            "r8-short",
            dict(self.meta, checkpoint="compact", no_labels=True, train_tokens=505790),
        )
        for short, tag, name in [
            (False, "r8", "original"),
            (True, "r8-short", "compact"),
        ]:
            self.args.no_labels = short
            await looper.run(self.args)
            self.assertEqual(self.evaluate.await_args.args[1], name)
            self.assertEqual(self.evaluate.await_args.args[-1].no_labels, short)
            metrics = json.loads(
                (self.root / "test" / tag / "metrics.json").read_text()
            )
            self.assertEqual(metrics["variant"], tag)
            self.assertEqual(metrics["n"], 3080)
        with self.assertRaisesRegex(SystemExit, "Completed"):
            await looper.run(self.args)
        self.train.assert_not_called()
