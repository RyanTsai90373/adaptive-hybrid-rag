"""Offline preparation checks; no network, retrieval model, or metric policy."""

import hashlib
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from prepare_scifact import prepare  # noqa: E402


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def fixture(path, change=None):
    corpus = [
        {"_id": "10", "title": "A title", "text": "  α  beta\n gamma delta epsilon\tzeta eta theta  ",
         "metadata": {"fixture": "source metadata"}},
        {"_id": "20", "title": "Another title", "text": "short abstract", "metadata": {}},
    ]
    queries = [{"_id": qid, "text": f"Claim {qid}", "metadata": {}} for qid in ("1", "2", "3")]
    tables = {"train": "1\t10\t1\n1\t20\t1\n2\t20\t1\n", "test": "3\t10\t1\n"}
    if change:
        change(corpus, queries, tables)
    with zipfile.ZipFile(path, "w") as archive:
        for name, records in (("corpus", corpus), ("queries", queries)):
            archive.writestr(f"scifact/{name}.jsonl", "".join(json.dumps(r) + "\n" for r in records))
        for split, body in tables.items():
            archive.writestr(f"scifact/qrels/{split}.tsv", "query-id\tcorpus-id\tscore\n" + body)
    return hashlib.sha256(path.read_bytes()).hexdigest()


class SciFactPreparationTest(unittest.TestCase):
    def test_windows_provenance_and_document_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "scifact.zip"
            checksum = fixture(archive)
            out = root / "train"
            m = prepare(archive, out, "train", size=4, overlap=1, expected_sha256=checksum)
            paragraphs = {p["paragraph_id"]: p for p in read_jsonl(out / "paragraphs.jsonl")}
            chunks = read_jsonl(out / "corpus.jsonl")
            self.assertEqual([(c["word_start"], c["word_end"]) for c in chunks[:3]],
                             [(0, 4), (3, 7), (6, 8)])
            for c in chunks:
                p = paragraphs[c["paragraph_id"]]
                self.assertEqual(c["text"], p["text"][c["char_start"]:c["char_end"]])
                self.assertEqual(c["doc_id"], p["doc_id"])
                self.assertFalse({"query_id", "score", "answer", "relevance"} & c.keys())
            self.assertEqual(chunks[0]["source_metadata"], {"fixture": "source metadata"})
            self.assertEqual(chunks[0]["chunk_id"], "scifact:doc:10:abstract:w4-o1:0-4")
            self.assertNotIn("A title", chunks[0]["text"])
            queries = read_jsonl(out / "queries.jsonl")
            self.assertEqual([q["query_id"] for q in queries], ["scifact:query:1", "scifact:query:2"])
            self.assertTrue(all("doc_id" not in q and "score" not in q for q in queries))
            qrels = read_jsonl(out / "qrels.jsonl")
            self.assertEqual(len(qrels), 3)  # Document labels are not multiplied by chunk count.
            self.assertTrue(all(q["annotation_granularity"] == "document" and "chunk_ids" not in q
                                for q in qrels))
            docs = read_jsonl(out / "documents.jsonl")
            self.assertEqual(docs[0]["chunk_ids"], [c["chunk_id"] for c in chunks[:3]])
            self.assertEqual(m["counts"]["queries_in_other_split"], 1)
            for name, checksum in m["output_sha256"].items():
                self.assertEqual(hashlib.sha256((out / name).read_bytes()).hexdigest(), checksum)

    def test_reproducibility_and_shared_corpus(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "scifact.zip"
            checksum = fixture(archive)
            for name, split in (("a", "train"), ("b", "train"), ("c", "test")):
                prepare(archive, root / name, split, expected_sha256=checksum)
            for p in (root / "a").iterdir():
                self.assertEqual(p.read_bytes(), (root / "b" / p.name).read_bytes())
            for name in ("corpus.jsonl", "paragraphs.jsonl", "documents.jsonl"):
                self.assertEqual((root / "a" / name).read_bytes(), (root / "c" / name).read_bytes())

    def test_invalid_annotations_fail_before_output(self):
        def duplicate_doc(c, q, t):
            c.append(c[0])

        def duplicate_query(c, q, t):
            q.append(q[0])

        def missing_doc(c, q, t):
            t["train"] = "1\t404\t1\n2\t20\t1\n"

        def missing_query(c, q, t):
            t["train"] = "404\t10\t1\n2\t20\t1\n"

        def duplicate_judgment(c, q, t):
            t["train"] += "1\t10\t1\n"

        def overlap(c, q, t):
            t["test"] += "1\t10\t1\n"

        def unassigned(c, q, t):
            q.append({"_id": "4", "text": "Unassigned claim", "metadata": {}})

        def blank_abstract(c, q, t):
            c[0]["text"] = " \t"

        def invalid_score(c, q, t):
            t["test"] = "3\t10\t2\n"

        for change in (duplicate_doc, duplicate_query, missing_doc, missing_query,
                       duplicate_judgment, overlap, unassigned, blank_abstract, invalid_score):
            with self.subTest(case=change.__name__), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                archive = root / "scifact.zip"
                checksum = fixture(archive, change)
                with self.assertRaises(ValueError):
                    prepare(archive, root / "out", "train", expected_sha256=checksum)
                self.assertFalse((root / "out").exists())

    def test_checksum_settings_and_overwrite_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "scifact.zip"
            checksum = fixture(archive)
            out = root / "out"
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                prepare(archive, out, "train")
            for size, overlap in ((0, 0), (4, 4), (4, -1)):
                with self.assertRaises(ValueError):
                    prepare(archive, out, "train", size, overlap, checksum)
            with self.assertRaisesRegex(ValueError, "no dev split"):
                prepare(archive, out, "dev", expected_sha256=checksum)
            self.assertFalse(out.exists())
            prepare(archive, out, "train", expected_sha256=checksum)
            original = (out / "manifest.json").read_bytes()
            with self.assertRaisesRegex(ValueError, "not empty"):
                prepare(archive, out, "train", expected_sha256=checksum)
            self.assertEqual((out / "manifest.json").read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
