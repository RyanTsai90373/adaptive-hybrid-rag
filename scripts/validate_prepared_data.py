"""Validate prepared source/provenance data, without retrieval or QA scoring."""

import argparse
import csv
import hashlib
import io
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from map_qasper_evidence import match_evidence


def require(condition, message):
    if not condition:
        raise ValueError(message)


def equal(actual, expected, label):
    require(actual == expected, f"{label}: differs from expected source/build")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def keyed(rows, field, label):
    result = {}
    for row in rows:
        require(isinstance(row, dict), f"{label}: expected JSON objects")
        key = row.get(field)
        require(isinstance(key, str) and bool(key), f"{label}: invalid {field}")
        require(key not in result, f"{label}: duplicate {field} {key}")
        result[key] = row
    require(bool(result), f"{label}: no records")
    return result


def verify_hashes(root, manifest, expected_files, field="output_sha256"):
    equal(set(manifest[field]), set(expected_files), f"{field} file set")
    for name, checksum in manifest[field].items():
        equal(sha256(root / name), checksum, f"{name} checksum")


def verify_chunks(root, manifest, expected_sources):
    paragraphs = keyed(read_jsonl(root / "paragraphs.jsonl"), "paragraph_id", "paragraphs")
    equal(paragraphs, expected_sources, "paragraph IDs/text/source metadata")
    chunks = keyed(read_jsonl(root / "corpus.jsonl"), "chunk_id", "corpus")
    size = manifest["chunking"]["size_words"]
    overlap = manifest["chunking"]["overlap_words"]
    require(type(size) is int and type(overlap) is int and 0 <= overlap < size,
            "Invalid chunk settings")
    by_paragraph = defaultdict(list)
    for cid, chunk in chunks.items():
        pid = chunk["paragraph_id"]
        require(pid in paragraphs, f"{cid}: unknown parent paragraph")
        parent = paragraphs[pid]
        metadata = {k: v for k, v in parent.items() if k != "text"}
        equal(set(chunk), set(metadata) | {"chunk_id", "text", "word_start", "word_end",
                                          "char_start", "char_end"}, f"{cid} fields")
        for key, value in metadata.items():
            equal(chunk[key], value, f"{cid} parent metadata {key}")
        require(all(type(chunk[k]) is int for k in ("word_start", "word_end", "char_start", "char_end")),
                f"{cid}: offsets must be integers")
        by_paragraph[pid].append(chunk)
    equal(set(by_paragraph), set(paragraphs), "paragraph/chunk coverage")
    # Compute expected window positions independently, rather than rerunning the
    # preparation helper: this catches missing/extra windows as well as bad slices.
    for pid, parent in paragraphs.items():
        require(isinstance(parent["text"], str) and bool(parent["text"].strip()),
                f"{pid}: empty or invalid source text")
        words = list(re.finditer(r"\S+", parent["text"]))
        step = size - overlap
        window_count = 1 + max(0, (len(words) - size + step - 1) // step)
        expected_ranges = [(i * step, min(i * step + size, len(words))) for i in range(window_count)]
        actual = by_paragraph[pid]
        equal([(c["word_start"], c["word_end"]) for c in actual], expected_ranges,
              f"{pid} complete ordered word windows")
        for c, (start, end) in zip(actual, expected_ranges):
            cs, ce = words[start].start(), words[end - 1].end()
            equal((c["char_start"], c["char_end"]), (cs, ce), f"{c['chunk_id']} character boundaries")
            equal(c["text"], parent["text"][cs:ce], f"{c['chunk_id']} exact source slice")
            equal(c["chunk_id"], f"{pid}:w{size}-o{overlap}:{start}-{end}", "deterministic chunk ID")
    equal(manifest["counts"]["paragraphs"], len(paragraphs), "paragraph count")
    equal(manifest["counts"]["chunks"], len(chunks), "chunk count")
    return paragraphs, chunks, {pid: [c["chunk_id"] for c in rows] for pid, rows in by_paragraph.items()}


def validate_qasper(root, source, manifest):
    split = manifest["split"]
    equal(source.name, f"qasper-{split}-v0.3.json", "QASPER source filename/split")
    raw = read_json(source)
    require(isinstance(raw, dict) and bool(raw), "Empty/invalid QASPER source")
    expected_sources, raw_queries = {}, {}
    blank_sources = 0
    headings = set()
    for paper_id, paper in sorted(raw.items()):
        doc_id = f"qasper:{paper_id}"
        sources = [("abstract", "Abstract", None, 0, paper["abstract"])]
        for si, section in enumerate(paper["full_text"]):
            headings.add((doc_id, " ".join((section["section_name"] or "").split())))
            sources.extend((f"s{si}:p{pi}", section["section_name"] or "", si, pi, text)
                           for pi, text in enumerate(section["paragraphs"]))
        for suffix, section, si, pi, text in sources:
            if not text.strip():
                blank_sources += 1
                continue
            pid = f"{doc_id}:{suffix}"
            expected_sources[pid] = {"dataset": "qasper", "split": split, "doc_id": doc_id,
                "paragraph_id": pid, "title": paper["title"], "section_name": section,
                "section_index": si, "paragraph_index": pi,
                "source_type": "abstract" if si is None else "paragraph", "text": text}
        for q in sorted(paper["qas"], key=lambda q: q["question_id"]):
            qid = f"qasper:{q['question_id']}"
            require(qid not in raw_queries, f"Duplicate source question {qid}")
            raw_queries[qid] = (doc_id, q)
    paragraphs, chunks, children = verify_chunks(root, manifest, expected_sources)
    equal(manifest["counts"]["papers"], len(raw), "paper count")
    queries = keyed(read_jsonl(root / "queries.jsonl"), "query_id", "queries")
    gold = keyed(read_jsonl(root / "gold.jsonl"), "query_id", "gold")
    equal(set(queries), set(raw_queries), "complete raw/query population")
    equal(set(gold), set(queries), "query/gold join")
    exact, normalized = defaultdict(list), defaultdict(list)
    for pid, p in paragraphs.items():
        exact[p["doc_id"], p["text"]].append(pid)
        normalized[p["doc_id"], " ".join(p["text"].split())].append(pid)
    audit, statuses, answerability_counts = [], Counter(), Counter()
    annotation_count = false_count = 0
    for qid, (doc_id, q) in raw_queries.items():
        equal(queries[qid], {"query_id": qid, "source_id": q["question_id"], "doc_id": doc_id,
                            "split": split, "text": q["question"]}, f"{qid} query/source")
        require(isinstance(q["question"], str) and bool(q["question"].strip()), f"{qid}: invalid question")
        g = gold[qid]
        flags = {a["answer"]["unanswerable"] for a in q["answers"]}
        answerability = ("no_annotations" if not flags else "disagreement" if len(flags) > 1
                         else "unanswerable" if True in flags else "answerable")
        equal(g["answerability"], answerability, f"{qid} answerability")
        answerability_counts[answerability] += 1
        equal(len(g["annotations"]), len(q["answers"]), f"{qid} annotation population")
        seen_annotations, all_paragraphs = set(), set()
        complete = answerability == "answerable"
        for a, original in zip(g["annotations"], q["answers"]):
            aid, answer = original["annotation_id"], original["answer"]
            require(aid not in seen_annotations, f"{qid}: duplicate annotation ID")
            seen_annotations.add(aid)
            equal(a["annotation_id"], aid, f"{qid} annotation ID")
            equal(json.dumps(a["answer"], sort_keys=True), json.dumps(answer, sort_keys=True),
                  f"{qid}/{aid} unchanged original answer")
            annotation_count += 1
            false_count += answer.get("yes_no") is False
            complete = complete and bool(answer["evidence"])
            expected_mapping, positive_paragraphs = [], set()
            for text in answer["evidence"]:
                # Reuse the existing mapping policy; validate the saved joins
                # against verified source text, without creating an evaluator.
                status, candidates = match_evidence(text, doc_id, exact, normalized, headings)
                statuses[status] += 1
                expected_mapping.append({"text": text, "status": status, "paragraph_ids": candidates})
                if status in {"exact", "whitespace_match"}:
                    if not answer["unanswerable"]:
                        positive_paragraphs.update(candidates)
                else:
                    complete = False
                    audit.append({"query_id": qid, "annotation_id": aid, "text": text,
                                  "status": status, "paragraph_ids": candidates})
            equal(a["evidence_mapping"], expected_mapping, f"{qid}/{aid} evidence mapping")
            equal(a["paragraph_ids"], sorted(positive_paragraphs), f"{qid}/{aid} positive paragraphs")
            equal(a["chunk_ids"], sorted(cid for pid in positive_paragraphs for cid in children[pid]),
                  f"{qid}/{aid} positive chunk join")
            all_paragraphs.update(positive_paragraphs)
        equal(g["paragraph_ids"], sorted(all_paragraphs), f"{qid} paragraph union")
        equal(g["chunk_ids"], sorted(cid for pid in all_paragraphs for cid in children[pid]), f"{qid} chunk union")
        equal(g["all_evidence_mapped"], complete, f"{qid} mapping completeness flag")
    equal(read_jsonl(root / "evidence_audit.jsonl"), audit, "complete evidence audit")
    counts = {"questions": len(queries), "annotations": annotation_count,
              "questions_with_mapped_evidence": sum(bool(g["paragraph_ids"]) for g in gold.values()),
              "questions_with_all_evidence_mapped": sum(g["all_evidence_mapped"] for g in gold.values()),
              "answerability": dict(sorted(answerability_counts.items())),
              "evidence_statuses": dict(sorted(statuses.items()))}
    equal(read_json(root / "evidence_manifest.json")["counts"], counts, "evidence manifest counts")
    return {**manifest["counts"], **counts, "audit_entries": len(audit),
            "skipped_blank_source_entries": blank_sources,
            "yes_no_false_annotations_preserved": false_count,
            "questions_not_fully_mapped": len(queries) - counts["questions_with_all_evidence_mapped"]}


def validate_scifact(root, source, manifest):
    split = manifest["split"]
    with zipfile.ZipFile(source) as archive:
        expected_members = {"scifact/corpus.jsonl", "scifact/queries.jsonl",
                            "scifact/qrels/train.tsv", "scifact/qrels/test.tsv"}
        equal(set(manifest["input_sha256"]), expected_members, "SciFact archive member set")
        members = {}
        for name, checksum in manifest["input_sha256"].items():
            equal(archive.namelist().count(name), 1, f"ZIP member {name}")
            members[name] = archive.read(name)
            equal(hashlib.sha256(members[name]).hexdigest(), checksum, f"ZIP member {name} checksum")
    raw_docs = keyed([json.loads(line) for line in members["scifact/corpus.jsonl"].splitlines()], "_id", "raw docs")
    raw_queries = keyed([json.loads(line) for line in members["scifact/queries.jsonl"].splitlines()], "_id", "raw queries")
    expected_sources = {}
    for sid, d in sorted(raw_docs.items()):
        doc_id = f"scifact:doc:{sid}"
        pid = f"{doc_id}:abstract"
        expected_sources[pid] = {"dataset": "scifact", "distribution": "beir", "split": "shared",
            "doc_id": doc_id, "source_id": sid, "paragraph_id": pid, "title": d["title"],
            "section_name": "Abstract", "section_index": None, "paragraph_index": 0,
            "source_type": "abstract", "source_metadata": d["metadata"], "text": d["text"]}
    paragraphs, chunks, children = verify_chunks(root, manifest, expected_sources)
    documents = keyed(read_jsonl(root / "documents.jsonl"), "doc_id", "documents")
    expected_docs = {}
    for sid, d in raw_docs.items():
        did = f"scifact:doc:{sid}"
        pid = f"{did}:abstract"
        expected_docs[did] = {"doc_id": did, "source_id": sid, "title": d["title"],
                              "paragraph_ids": [pid], "chunk_ids": children[pid]}
    equal(documents, expected_docs, "complete document/source/chunk mapping")
    selected, split_queries = {}, {}
    for s in ("train", "test"):
        reader = csv.reader(io.StringIO(members[f"scifact/qrels/{s}.tsv"].decode()), delimiter="\t")
        equal(next(reader), ["query-id", "corpus-id", "score"], f"{s} qrels header")
        triples, seen = [], set()
        for row in reader:
            require(len(row) == 3, f"{s}: invalid qrel row")
            qid, did, score = row[0], row[1], int(row[2])
            require(qid in raw_queries and did in raw_docs, f"{s}: broken source qrel join")
            require((qid, did) not in seen and score == 1, f"{s}: duplicate or nonbinary qrel")
            seen.add((qid, did))
            triples.append((qid, did, score))
        require(bool(triples), f"{s}: empty source qrels")
        selected[s] = sorted(triples)
        split_queries[s] = {r[0] for r in triples}
    require(not split_queries["train"] & split_queries["test"], "Source train/test query overlap")
    equal(split_queries["train"] | split_queries["test"], set(raw_queries), "all source query split membership")
    queries = keyed(read_jsonl(root / "queries.jsonl"), "query_id", "queries")
    expected_queries = {f"scifact:query:{qid}": {"dataset": "scifact", "query_id": f"scifact:query:{qid}",
        "source_id": qid, "split": split, "text": raw_queries[qid]["text"],
        "source_metadata": raw_queries[qid]["metadata"]} for qid in split_queries[split]}
    equal(queries, expected_queries, "complete unchanged split queries")
    expected_qrels = [{"query_id": f"scifact:query:{qid}", "doc_id": f"scifact:doc:{did}",
        "source_query_id": qid, "source_doc_id": did, "score": score,
        "split": split, "annotation_granularity": "document"} for qid, did, score in selected[split]]
    equal(read_jsonl(root / "qrels.jsonl"), expected_qrels, "unchanged document relevance/query joins")
    equal(manifest["annotation_granularity"], "document", "relevance granularity")
    equal(manifest["corpus_split"], "shared", "shared corpus split")
    counts = {"papers": len(raw_docs), "paragraphs": len(paragraphs), "chunks": len(chunks),
              "source_queries": len(raw_queries), "questions": len(queries), "qrels": len(expected_qrels),
              "queries_in_other_split": len(raw_queries) - len(queries),
              "excluded_corpus_records": 0, "excluded_selected_queries": 0,
              "upstream_splits": {s: {"questions": len(split_queries[s]), "qrels": len(selected[s])}
                                  for s in ("train", "test")}}
    equal(manifest["counts"], counts, "SciFact manifest counts")
    return counts


def compare_splits(root, peer, dataset):
    current_manifest, peer_manifest = read_json(root / "manifest.json"), read_json(peer / "manifest.json")
    equal(peer_manifest["dataset"], dataset, "peer dataset")
    require(current_manifest["split"] != peer_manifest["split"], "Peer must be a different split")
    queries = [keyed(read_jsonl(p / "queries.jsonl"), "query_id", "split queries") for p in (root, peer)]
    require(not set(queries[0]) & set(queries[1]), "Query IDs overlap across splits")
    docs = [{c["doc_id"] for c in read_jsonl(p / "corpus.jsonl")} for p in (root, peer)]
    if dataset == "qasper":
        require(not docs[0] & docs[1], "QASPER paper IDs overlap across splits")
    else:
        equal(sha256(root / "corpus.jsonl"), sha256(peer / "corpus.jsonl"), "shared SciFact corpus bytes")
    return {"peer_split": peer_manifest["split"], "query_id_overlap": 0,
            "document_id_overlap": len(docs[0] & docs[1]),
            "exact_question_text_overlap": len({q["text"] for q in queries[0].values()} &
                                               {q["text"] for q in queries[1].values()})}


def validate(root, source, manifest_dir=None, peer=None):
    manifest = read_json(root / "manifest.json")
    dataset, split = manifest["dataset"], manifest["split"]
    require((dataset, split) in {("qasper", "train"), ("qasper", "dev"), ("qasper", "test"),
                                 ("scifact", "train"), ("scifact", "test")}, "Unsupported dataset/split")
    equal(manifest["source_file"], source.name, "source filename")
    equal(sha256(source), manifest["source_sha256"], "raw source checksum")
    files = (["paragraphs.jsonl", "corpus.jsonl"] if dataset == "qasper" else
             ["paragraphs.jsonl", "corpus.jsonl", "documents.jsonl", "queries.jsonl", "qrels.jsonl"])
    verify_hashes(root, manifest, files)
    if dataset == "qasper":
        evidence = read_json(root / "evidence_manifest.json")
        for key in ("dataset", "split", "source_file", "source_sha256"):
            equal(evidence[key], manifest[key], f"evidence manifest {key}")
        verify_hashes(root, evidence, ["paragraphs.jsonl", "corpus.jsonl", "manifest.json"], "input_sha256")
        verify_hashes(root, evidence, ["queries.jsonl", "gold.jsonl", "evidence_audit.jsonl"])
    if manifest_dir:
        equal((root / "manifest.json").read_bytes(), (manifest_dir / f"{dataset}-{split}.json").read_bytes(),
              "tracked manifest copy")
        if dataset == "qasper":
            equal((root / "evidence_manifest.json").read_bytes(),
                  (manifest_dir / f"qasper-{split}-evidence.json").read_bytes(), "tracked evidence manifest copy")
    counts = (validate_qasper if dataset == "qasper" else validate_scifact)(root, source, manifest)
    result = {"status": "pass", "dataset": dataset, "split": split,
              "manifest_sha256": sha256(root / "manifest.json"), "counts": counts,
              "checks": ["source/output checksum chain", "unique deterministic IDs", "raw source metadata/text",
                         "complete chunk boundaries/coverage", "query/annotation joins and population"],
              "scope": "structural provenance validation; no retrieval/QA scoring or population changes"}
    if peer:
        result["cross_split"] = compare_splits(root, peer, dataset)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Original QASPER JSON or BEIR-SciFact ZIP")
    parser.add_argument("--processed-dir", type=Path, required=True)
    parser.add_argument("--manifest-dir", type=Path, help="Also check tracked manifest copies")
    parser.add_argument("--compare-with", type=Path, help="Check split ID/corpus relationships and report exact text overlap")
    parser.add_argument("--report", type=Path, help="Save JSON validation summary to a new local file")
    args = parser.parse_args()
    try:
        if args.report:
            require(not args.report.exists(), "Report already exists; choose a new path")
        result = validate(args.processed_dir, args.source, args.manifest_dir, args.compare_with)
        text = json.dumps(result, indent=2) + "\n"
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            with args.report.open("x", encoding="utf-8") as file:
                file.write(text)
    except (ValueError, OSError, KeyError, TypeError, zipfile.BadZipFile) as error:
        parser.error(str(error))
    print(text, end="")


if __name__ == "__main__":
    main()
