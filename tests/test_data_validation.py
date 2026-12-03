"""Check that validation rejects semantic corruption even after hashes refresh."""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from test_scifact_preparation import fixture


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from prepare_scifact import prepare  # noqa: E402
from validate_prepared_data import validate  # noqa: E402


def write_json(path, value):
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")


def change_row(path, change):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    change(rows)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def refresh_hashes(root):
    for name in ("manifest.json", "evidence_manifest.json"):
        path = root / name
        if not path.exists():
            continue
        manifest = json.loads(path.read_text())
        for key in ("input_sha256", "output_sha256"):
            for filename in manifest.get(key, {}):
                if (root / filename).is_file():
                    manifest[key][filename] = hashlib.sha256((root / filename).read_bytes()).hexdigest()
        write_json(path, manifest)


def qasper_fixture(root):
    source = root / "qasper-train-v0.3.json"
    text = "alpha  beta\ngamma delta epsilon zeta"
    qas = []
    for number, evidence in enumerate(([text], [" ".join(text.split())], ["Repeated text."], [],
                                        [text, "FLOAT SELECTED: table caption"])):
        answer = {"unanswerable": number == 3, "yes_no": False if number == 0 else None,
                  "extractive_spans": [], "free_form_answer": "" if number in (0, 3) else "An answer",
                  "evidence": evidence, "highlighted_evidence": []}
        qas.append({"question_id": str(number), "question": f"Question {number}?",
                    "answers": [{"annotation_id": str(number), "answer": answer}]})
    write_json(source, {"paper": {"title": "Title", "abstract": "short abstract",
        "full_text": [{"section_name": "Body", "paragraphs": [text, "Repeated text.", "Repeated text.", ""]}],
        "qas": qas}})
    output = root / "prepared"
    for script, args in (("prepare_qasper.py", ["--split", "train", "--output-dir", str(output),
                                               "--chunk-words", "4", "--overlap-words", "1"]),
                         ("map_qasper_evidence.py", ["--processed-dir", str(output)])):
        subprocess.run([sys.executable, str(ROOT / "scripts" / script), str(source), *args],
                       check=True, capture_output=True)
    return source, output


class DataValidationTest(unittest.TestCase):
    def test_qasper_population_annotations_and_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, output = qasper_fixture(Path(tmp))
            before = {p.name: p.read_bytes() for p in output.iterdir()}
            report = validate(output, source)
            self.assertEqual(report["status"], "pass")
            self.assertEqual(report["counts"]["questions"], 5)
            self.assertEqual(report["counts"]["questions_with_all_evidence_mapped"], 2)
            self.assertEqual(report["counts"]["questions_not_fully_mapped"], 3)
            self.assertEqual(report["counts"]["skipped_blank_source_entries"], 1)
            self.assertEqual(report["counts"]["yes_no_false_annotations_preserved"], 1)
            self.assertEqual(before, {p.name: p.read_bytes() for p in output.iterdir()})

    def test_qasper_gold_corruption_with_refreshed_checksums(self):
        def missing_gold(rows):
            rows.pop()

        def lost_no_answer(rows):
            rows[0]["annotations"][0]["answer"]["yes_no"] = 0  # JSON false must stay a boolean.

        def wrong_chunk_join(rows):
            rows[0]["chunk_ids"] = ["not-a-chunk"]

        def ambiguous_as_positive(rows):
            rows[2]["paragraph_ids"] = ["qasper:paper:s0:p1"]

        for change in (missing_gold, lost_no_answer, wrong_chunk_join, ambiguous_as_positive):
            with self.subTest(case=change.__name__), tempfile.TemporaryDirectory() as tmp:
                source, output = qasper_fixture(Path(tmp))
                change_row(output / "gold.jsonl", change)
                refresh_hashes(output)
                with self.assertRaises(ValueError):
                    validate(output, source)

    def test_checksum_failure_and_independent_chunk_checks(self):
        def wrong_boundary(rows):
            rows[0]["char_end"] += 1

        def missing_window(rows):
            rows.pop(1)

        def wrong_parent(rows):
            rows[0]["doc_id"] = "other-paper"

        def duplicate_chunk(rows):
            rows.append(rows[0])

        for change in (wrong_boundary, missing_window, wrong_parent, duplicate_chunk):
            with self.subTest(case=change.__name__), tempfile.TemporaryDirectory() as tmp:
                source, output = qasper_fixture(Path(tmp))
                change_row(output / "corpus.jsonl", change)
                with self.assertRaisesRegex(ValueError, "checksum"):
                    validate(output, source)
                refresh_hashes(output)
                with self.assertRaises(ValueError):
                    validate(output, source)

    def test_scifact_document_joins_shared_corpus_and_split_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "scifact.zip"
            checksum = fixture(source)
            for split in ("train", "test"):
                prepare(source, root / split, split, expected_sha256=checksum)
                self.assertEqual(validate(root / split, source)["status"], "pass")
            report = validate(root / "train", source, peer=root / "test")
            self.assertEqual(report["cross_split"]["document_id_overlap"], 2)
            self.assertEqual(report["cross_split"]["query_id_overlap"], 0)
            peer_queries = root / "test" / "queries.jsonl"
            original = peer_queries.read_bytes()
            change_row(peer_queries, lambda rows: rows[0].update(query_id="scifact:query:1"))
            with self.assertRaisesRegex(ValueError, "Query IDs overlap"):
                validate(root / "train", source, peer=root / "test")
            peer_queries.write_bytes(original)
            change_row(root / "train" / "qrels.jsonl", lambda rows: rows[0].update(doc_id="scifact:doc:404"))
            refresh_hashes(root / "train")
            with self.assertRaisesRegex(ValueError, "document relevance"):
                validate(root / "train", source)

    def test_scifact_mapping_and_query_population_corruption(self):
        for filename, change in (
            ("documents.jsonl", lambda rows: rows[0].update(chunk_ids=["unknown"])),
            ("queries.jsonl", lambda rows: rows.pop()),
            ("qrels.jsonl", lambda rows: rows.append(rows[0])),
        ):
            with self.subTest(file=filename), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                source = root / "scifact.zip"
                checksum = fixture(source)
                output = root / "train"
                prepare(source, output, "train", expected_sha256=checksum)
                change_row(output / filename, change)
                refresh_hashes(output)
                with self.assertRaises(ValueError):
                    validate(output, source)


if __name__ == "__main__":
    unittest.main()
