"""Regression tests for label diagnostics and repeat protection."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from benchmark import diagnose as d


class DiagnosticTests(unittest.IsolatedAsyncioTestCase):
    def test_filter(self):
        rows = [d.Row("x", d.DEPOSIT), d.Row("y", d.TRANSFER)]
        self.assertEqual(d.counts(rows, [d.TRANSFER, d.TRANSFER]), {d.TRANSFER: 1})

    async def test_probe_reuses_cache(self):
        rows = [d.Row("x", d.DEPOSIT)]
        with (
            TemporaryDirectory() as tmp,
            patch.dict("os.environ", {"LOOPER_API_KEY": "offline"}),
            patch.object(d, "evaluate", return_value=[d.TRANSFER]) as evaluate,
        ):
            path = Path(tmp) / "probe.json"
            for _ in range(2):
                await d.probe("saved", rows, None, path)
            evaluate.assert_awaited_once()
            with self.assertRaises(ValueError):
                await d.probe("different", rows, None, path)

    def test_default_reads_validation_only(self):
        with (
            patch("sys.argv", ["diagnose"]),
            patch.object(d, "validation", return_value="saved"),
            patch.object(d, "probe") as hosted,
        ):
            d.main()
        hosted.assert_not_called()
