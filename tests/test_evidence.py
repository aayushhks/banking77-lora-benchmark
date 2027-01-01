"""Test offline verification without requiring local hosted runs."""

import io
import json
import sys
import unittest
from contextlib import chdir, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from benchmark import evidence as e
from benchmark.paired import paired


class EvidenceTests(unittest.TestCase):
    def test_paired_replay_and_redaction(self):
        labels = [f"intent_{i}" for i in range(77)]
        rows = [e.Row("private", y) for _ in range(40) for y in labels]
        full = [r.label for r in rows]
        short = full.copy()
        full[0] = labels[2]
        short[1] = "free form output"
        short[77] = labels[3]
        counts = e.aggregate(rows, full, short, labels)
        self.assertNotIn("free form output", str(counts))
        self.assertNotIn("private", str(counts))
        reports = [e.score(rows, pred, labels) for pred in (full, short)]
        stats, _ = paired(rows, full, short)
        verdict = e.prompt_verdict(stats["low"], stats["high"])
        expected = {
            **stats,
            "low_pp_rounded": round(stats["low"], 2),
            "high_pp_rounded": round(stats["high"], 2),
            "verdict": verdict,
        }
        self.assertEqual(e.verify(counts, reports, expected), (stats, verdict))
        expected["fixed"] += 1
        with self.assertRaisesRegex(ValueError, "fixed"):
            e.verify(counts, reports, expected)
        counts.popitem()
        with self.assertRaisesRegex(ValueError, "40 examples"):
            e.verify(counts, reports, expected)

    def test_reject_duplicate_count(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "counts.csv"
            path.write_text("actual,full,short,count\na,a,a,1\n")
            self.assertEqual(e.read_counts(path), {("a", "a", "a"): 1})
            path.write_text(path.read_text() + "a,a,a,1\n")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                e.read_counts(path)

    @unittest.skipUnless(
        e.TABLE.exists(), "Group local predictions with --export first"
    )
    def test_published_counts(self):

        with patch.object(sys, "argv", ["benchmark.evidence"]):
            e.main()

    def test_local_export_and_offline_read(self):

        labels = [f"intent_{i}" for i in range(77)]
        rows = [e.Row("private", y) for _ in range(40) for y in labels]
        ds = SimpleNamespace(test=rows, labels=labels)
        full = [r.label for r in rows]
        short = full.copy()
        short[400] = "unsafe text"
        with (
            TemporaryDirectory() as tmp,
            patch.object(e, "TABLE", Path(tmp) / "table.csv"),
            patch.object(e, "REPORTS", Path(tmp)),
            patch("benchmark.data.load", return_value=ds),
            redirect_stdout(io.StringIO()),
            chdir(tmp),
        ):
            for tag, pred in zip(e.TAGS, (full, short), strict=True):
                folder = Path("runs/test") / tag
                folder.mkdir(parents=True)
                data = e.score(rows, pred, labels)
                data["split_sha256"] = e.fingerprint(rows)
                (e.REPORTS / f"{tag}-test.json").write_text(json.dumps(data))
                (folder / "metrics.json").write_text(
                    json.dumps({**data, "checkpoint": "private"})
                )
                with (folder / "predictions.jsonl").open("w") as file:
                    for i, p in enumerate(pred):
                        print(
                            json.dumps(
                                {
                                    "index": i,
                                    "actual": rows[i].label,
                                    "prediction": p,
                                }
                            ),
                            file=file,
                        )
            stats, _ = paired(rows, full, short)
            summary = {
                **stats,
                "low_pp_rounded": round(stats["low"], 2),
                "high_pp_rounded": round(stats["high"], 2),
                "verdict": e.prompt_verdict(stats["low"], stats["high"]),
            }
            (e.REPORTS / "paired-test.json").write_text(json.dumps(summary))
            with patch("sys.argv", ["evidence", "--export"]):
                e.main()
            self.assertNotIn("unsafe text", e.TABLE.read_text())
            with patch("sys.argv", ["evidence"]):
                e.main()
