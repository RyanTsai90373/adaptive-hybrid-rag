"""Prepare the pinned BEIR-SciFact archive without importing retrieval packages.

Reuse QASPER's source-slice windowing. Only abstract text enters corpus.jsonl;
document relevance is exported separately and is not chunk-level evidence.
"""

import argparse
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

from prepare_qasper import word_windows


SOURCE_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
ARCHIVE_SHA256 = "536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165"
MEMBERS = ("corpus.jsonl", "queries.jsonl", "qrels/train.tsv", "qrels/test.tsv")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_records(data, name, title=False):
    records = {}
    for line_number, line in enumerate(data.decode("utf-8").splitlines(), 1):
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"{name}:{line_number}: expected a JSON object")
        source_id = row.get("_id")
        if not isinstance(source_id, str) or not source_id or any(c.isspace() for c in source_id):
            raise ValueError(f"{name}:{line_number}: invalid _id")
        if source_id in records:
            raise ValueError(f"{name}: duplicate _id {source_id}")
        if not isinstance(row.get("text"), str) or not row["text"].strip():
            raise ValueError(f"{name}:{source_id}: empty or invalid text; no records silently excluded")
        if title and not isinstance(row.get("title"), str):
            raise ValueError(f"{name}:{source_id}: invalid title")
        if not isinstance(row.get("metadata"), dict):
            raise ValueError(f"{name}:{source_id}: invalid metadata")
        records[source_id] = row
    if not records:
        raise ValueError(f"{name}: no records")
    return records


def load_archive(path, expected_sha256):
    raw = path.read_bytes()
    archive_hash = digest(raw)
    if archive_hash != expected_sha256:
        raise ValueError(f"Archive SHA-256 mismatch: expected {expected_sha256}, got {archive_hash}")
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        names = archive.namelist()
        members = {}
        # Read only known members, without extracting paths from the ZIP.
        for name in MEMBERS:
            member = f"scifact/{name}"
            if names.count(member) != 1:
                raise ValueError(f"Expected exactly one archive member {member}")
            members[name] = archive.read(member)

    corpus = read_records(members["corpus.jsonl"], "corpus.jsonl", title=True)
    queries = read_records(members["queries.jsonl"], "queries.jsonl")
    judgments, query_sets = {}, {}
    for split in ("train", "test"):
        name = f"qrels/{split}.tsv"
        reader = csv.reader(io.StringIO(members[name].decode("utf-8")), delimiter="\t")
        if next(reader, None) != ["query-id", "corpus-id", "score"]:
            raise ValueError(f"{name}: unexpected header")
        rows, seen = [], set()
        for line_number, row in enumerate(reader, 2):
            if len(row) != 3:
                raise ValueError(f"{name}:{line_number}: expected three columns")
            qid, doc_id, score_text = row
            score = int(score_text)
            if qid not in queries or doc_id not in corpus:
                raise ValueError(f"{name}:{line_number}: qrel references a missing query/document")
            if score != 1:
                raise ValueError(f"{name}:{line_number}: expected positive binary document relevance")
            if (qid, doc_id) in seen:
                raise ValueError(f"{name}:{line_number}: duplicate query/document judgment")
            seen.add((qid, doc_id))
            rows.append((qid, doc_id, score))
        if not rows:
            raise ValueError(f"{name}: no relevance judgments")
        judgments[split] = sorted(rows)
        query_sets[split] = {row[0] for row in rows}
    if query_sets["train"] & query_sets["test"]:
        raise ValueError("Train/test query IDs overlap")
    if query_sets["train"] | query_sets["test"] != set(queries):
        raise ValueError("Queries outside upstream train/test qrels; refusing silent population changes")
    return corpus, queries, judgments, members, archive_hash


def write_jsonl(path, rows):
    with path.open("x", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def prepare(archive_path, output_dir, split, size=180, overlap=30,
            expected_sha256=ARCHIVE_SHA256):
    if split not in ("train", "test"):
        raise ValueError("split must be train or test (BEIR-SciFact has no dev split)")
    if not 0 <= overlap < size:
        raise ValueError("Require 0 <= overlap-words < chunk-words")
    # An output directory is a complete build, never a partially reused build.
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("Output directory is not empty; choose a new output directory")
    corpus, queries, judgments, members, archive_hash = load_archive(archive_path, expected_sha256)
    paragraphs, chunks, documents = [], [], []
    policy = f"w{size}-o{overlap}"
    for source_id, doc in sorted(corpus.items()):
        doc_id = f"scifact:doc:{source_id}"
        paragraph_id = f"{doc_id}:abstract"
        metadata = {
            "dataset": "scifact", "distribution": "beir", "split": "shared",
            "doc_id": doc_id, "source_id": source_id,
            "paragraph_id": paragraph_id, "title": doc["title"],
            "section_name": "Abstract", "section_index": None, "paragraph_index": 0,
            "source_type": "abstract", "source_metadata": doc["metadata"],
        }
        paragraphs.append({**metadata, "text": doc["text"]})
        doc_chunks = []
        for ws, we, cs, ce in word_windows(doc["text"], size, overlap):
            chunk_id = f"{paragraph_id}:{policy}:{ws}-{we}"
            chunks.append({**metadata, "chunk_id": chunk_id, "text": doc["text"][cs:ce],
                           "word_start": ws, "word_end": we, "char_start": cs, "char_end": ce})
            doc_chunks.append(chunk_id)
        documents.append({"doc_id": doc_id, "source_id": source_id, "title": doc["title"],
                          "paragraph_ids": [paragraph_id], "chunk_ids": doc_chunks})

    selected_ids = sorted({row[0] for row in judgments[split]})
    query_rows = [{"dataset": "scifact", "query_id": f"scifact:query:{qid}",
                   "source_id": qid, "split": split, "text": queries[qid]["text"],
                   "source_metadata": queries[qid]["metadata"]} for qid in selected_ids]
    # No parent document, qrel, reference answer or stance label in queries/corpus.
    qrels = [{"query_id": f"scifact:query:{qid}", "doc_id": f"scifact:doc:{doc_id}",
              "source_query_id": qid, "source_doc_id": doc_id, "score": score,
              "split": split, "annotation_granularity": "document"}
             for qid, doc_id, score in judgments[split]]
    rows_by_file = {"paragraphs.jsonl": paragraphs, "corpus.jsonl": chunks,
                    "documents.jsonl": documents, "queries.jsonl": query_rows, "qrels.jsonl": qrels}
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in rows_by_file.items():
        write_jsonl(output_dir / name, rows)

    manifest = {
        "schema_version": 1, "dataset": "scifact", "distribution": "beir",
        "version": "archive-sha256:" + archive_hash, "split": split, "corpus_split": "shared",
        "source_file": archive_path.name, "source_url": SOURCE_URL, "source_sha256": archive_hash,
        "input_sha256": {f"scifact/{name}": digest(data) for name, data in members.items()},
        "chunking": {"size_words": size, "overlap_words": overlap,
                     "text_scope": "abstract only; title retained as metadata",
                     "boundaries": "one BEIR abstract per source; exclusive word/character ends"},
        "annotation_granularity": "document",
        "relevance_mapping": "qrels.doc_id -> documents.doc_id -> chunk_ids; chunks are not evidence labels",
        "query_selection": "all query IDs in the chosen upstream qrels split; no subsampling",
        "experiment_policy": "upstream splits preserved; development/final roles await Member 4 agreement",
        "counts": {"papers": len(corpus), "paragraphs": len(paragraphs), "chunks": len(chunks),
                   "source_queries": len(queries), "questions": len(query_rows), "qrels": len(qrels),
                   "queries_in_other_split": len(queries) - len(query_rows),
                   "excluded_corpus_records": 0, "excluded_selected_queries": 0,
                   "upstream_splits": {s: {"questions": len({r[0] for r in rows}), "qrels": len(rows)}
                                       for s, rows in judgments.items()}},
        "output_sha256": {name: digest((output_dir / name).read_bytes()) for name in rows_by_file},
    }
    with (output_dir / "manifest.json").open("x", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description="Prepare pinned BEIR-SciFact archive for chunk retrieval.")
    parser.add_argument("input", type=Path, help="Official scifact.zip (no extraction required)")
    parser.add_argument("--split", required=True, choices=["train", "test"])
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--chunk-words", type=int, default=180)
    parser.add_argument("--overlap-words", type=int, default=30)
    args = parser.parse_args()
    try:
        manifest = prepare(args.input, args.output_dir, args.split, args.chunk_words, args.overlap_words)
    except (ValueError, OSError, zipfile.BadZipFile) as error:
        parser.error(str(error))
    print(json.dumps(manifest["counts"], indent=2))


if __name__ == "__main__":
    main()
