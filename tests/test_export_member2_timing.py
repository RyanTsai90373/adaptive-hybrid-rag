import contextlib
import gzip
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from export_member2_timing import main


class ExportTimingTests(unittest.TestCase):
    def test_exports_one_latency_per_query_and_checks_run_hash(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "runs"
            for dataset in ("scifact-test", "qasper-dev"):
                trial = root / dataset / "trial-1"
                trial.mkdir(parents=True)
                for system in ("bm25", "dense-bge-m3", "rrf"):
                    path = trial / (system + ".jsonl")
                    row = {"query_id": "q1", "latency_ms": 1.2}
                    path.write_text((json.dumps(row) + "\n") * 2)
                    manifest = {"output_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()}}
                    path.with_suffix(".manifest.json").write_text(json.dumps(manifest))
            output = Path(folder) / "export"
            with patch.object(sys, "argv", ["export", str(root), str(output)]), contextlib.redirect_stdout(io.StringIO()):
                main()
            with gzip.open(output / "per-query.jsonl.gz", "rt") as handle:
                records = [json.loads(line) for line in handle]
            self.assertEqual(len(records), 6)
            self.assertTrue(all(row["latency_ms"] == 1.2 for row in records))
            (root / "scifact-test/trial-1/bm25.jsonl").write_text("tampered\n")
            with patch.object(sys, "argv", ["export", str(root), str(Path(folder) / "bad")]):
                with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                    main()


if __name__ == "__main__":
    unittest.main()
