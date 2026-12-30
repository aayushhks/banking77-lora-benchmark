"""Offline regression checks for the capped rank-32 comparison."""

import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from benchmark import efficiency as e


class EfficiencyTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = self.enterContext(TemporaryDirectory())
        self.root = Path(tmp)
        self.enterContext(patch.object(e, "ROOT", self.root))
        self.output = self.enterContext(redirect_stdout(io.StringIO()))
        self.plan = {"sizes": [16] * 20, "full_tokens": 9200}
        self.prompt = SimpleNamespace(example=lambda r: r)
        self.rows = list(range(320))

    def trainer(self):
        trainer = AsyncMock(run_id="mock")
        trainer.optim_step.return_value.result.side_effect = [
            SimpleNamespace(step=i, weighted_targets=4, loss_sum=1, num_tokens=16)
            for i in range(1, 21)
        ]
        return trainer

    async def test_serial_waits_before_optimizer(self):
        trainer = self.trainer()
        stream = e.serial(trainer, self.rows, self.prompt)
        self.assertEqual((await anext(stream)).step, 1)
        self.assertEqual(
            [c[0] for c in trainer.mock_calls],
            [
                "forward_backward",
                "forward_backward().result",
                "optim_step",
                "optim_step().result",
            ],
        )
        await stream.aclose()

    async def test_matched_pair(self):
        with (
            patch.object(e.ServiceClient, "Config") as cfg,
            patch.object(e, "getpass", return_value="fake"),
        ):
            service = AsyncMock()
            cfg.return_value.build = AsyncMock()
            cfg.return_value.build.return_value.__aenter__.return_value = service
            for mode in ("serial", "queued"):
                trainer = self.trainer()
                service.create_training_client.return_value = trainer
                with patch.object(e, "perf_counter", side_effect=range(24)):
                    await e.execute(mode, self.plan, self.rows, self.prompt, None)
                self.assertEqual(trainer.optim_step.await_count, 20)
                batches = [
                    call.args[0] for call in trainer.forward_backward.await_args_list
                ]
                self.assertEqual([row for batch in batches for row in batch], self.rows)
                trainer.save_state.assert_not_awaited()
                service.create_sampling_client.assert_not_awaited()
                result = json.loads((self.root / mode / "summary.json").read_text())
                self.assertEqual(result["warm_tokens_per_second"], 16)
                self.assertEqual(result["mean_loss"], 0.25)
            e.report(self.plan, [1, 2])
            self.assertIn("1.000x", self.output.getvalue())
            self.assertIn("$2.0000", self.output.getvalue())
            with self.assertRaises(SystemExit):
                e.report(dict(self.plan, rank=8))

    async def test_existing_partial_run_blocks_retry(self):
        (self.root / "serial").mkdir()
        with (
            patch.object(e.ServiceClient, "Config") as cfg,
            self.assertRaises(SystemExit),
        ):
            await e.execute("serial", self.plan, self.rows, self.prompt, None)
        cfg.assert_not_called()

    async def test_invalid_loss_aborts(self):
        trainer = self.trainer()
        trainer.optim_step.return_value.result.side_effect = [
            SimpleNamespace(step=1, weighted_targets=1, loss_sum=float("nan"))
        ]
        with self.assertRaisesRegex(RuntimeError, "Invalid loss"):
            await e.measure(
                trainer, "serial", self.rows, self.prompt, self.plan["sizes"], self.root
            )
        self.assertEqual(trainer.optim_step.await_count, 1)

    def test_default_plan(self):
        with (
            patch("sys.argv", ["efficiency"]),
            patch.object(e, "execute") as execute,
            patch.object(e, "getpass") as key,
        ):
            e.main()
        execute.assert_not_called()
        key.assert_not_called()
        self.assertIn("142,017 tokens per mode", self.output.getvalue())
        self.assertFalse(list(self.root.iterdir()))
