import argparse
import hashlib
import json
import time
from pathlib import Path

from dense_retrieve import model_revision
# Import torch (via sentence-transformers) before FAISS: the reverse order segfaults
# on macOS when both bundle their own OpenMP runtime.
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np


def read_jsonl(path):
    with path.open(encoding="utf-8") as file:
        for line in file:
            yield json.loads(line)


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as file:
        for block in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def build_index(corpus_path, model, batch_size):
    """Tokenize and embed in bounded batches, preserving corpus order."""
    if batch_size < 1:
        raise ValueError('batch-size must be positive')
    index, chunk_ids, max_tokens, encode_seconds = None, [], 0, 0.0
    seen = set()
    texts = []
    def add_batch():
        nonlocal index, encode_seconds
        if not texts:
            return
        start = time.perf_counter()
        vectors = np.asarray(model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                          convert_to_numpy=True, show_progress_bar=False), dtype=np.float32)
        encode_seconds += time.perf_counter() - start
        if vectors.ndim != 2 or vectors.shape[0] != len(texts) or not np.isfinite(vectors).all():
            raise ValueError('invalid embedding batch')
        if index is None:
            index = faiss.IndexFlatIP(vectors.shape[1])
        if vectors.shape[1] != index.d:
            raise ValueError('embedding dimensions changed')
        index.add(vectors)
        texts.clear()
    for chunk in read_jsonl(corpus_path):
        chunk_id, text = chunk['chunk_id'], chunk['text']
        if not isinstance(chunk_id, str) or not chunk_id or chunk_id in seen or not isinstance(text, str) or not text.strip():
            raise ValueError('invalid or duplicate corpus chunk')
        token_count = len(model.tokenizer(text, truncation=False)['input_ids'])
        if token_count > model.max_seq_length:
            raise ValueError(f'chunk {chunk_id} has {token_count} tokens, exceeds {model.max_seq_length}')
        max_tokens = max(max_tokens, token_count)
        seen.add(chunk_id)
        chunk_ids.append(chunk_id)
        texts.append(text)
        if len(texts) == batch_size:
            add_batch()
            if len(chunk_ids) % 100 == 0:
                print(f'Indexed {len(chunk_ids)} chunks', flush=True)
    add_batch()
    if index is None:
        raise ValueError('corpus has no chunks')
    return index, chunk_ids, max_tokens, encode_seconds


def main():
    parser = argparse.ArgumentParser(description="Embed prepared chunks and build an exact FAISS index.")
    parser.add_argument("--processed-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default="BAAI/bge-m3")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", help="Default: sentence-transformers' automatic choice")
    parser.add_argument("--model-dtype", choices=["float32", "float16"], default="float32",
                        help="float16 reduces model memory but may change rankings")
    parser.add_argument("--revision", help="Pin the Hugging Face model revision (commit hash)")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('batch-size must be positive')

    paths = {name: args.output_dir / name
             for name in ("index.faiss", "chunk_ids.json", "dense_index_manifest.json")}
    if any(path.exists() for path in paths.values()):
        parser.error("Index outputs already exist; choose a new output directory")

    manifest = json.loads((args.processed_dir / "manifest.json").read_text(encoding="utf-8"))
    corpus_path = args.processed_dir / "corpus.jsonl"
    corpus_hash = sha256(corpus_path)
    if corpus_hash != manifest["output_sha256"]["corpus.jsonl"]:
        parser.error("corpus.jsonl differs from the preprocessing manifest")
    model = SentenceTransformer(args.model, device=args.device, revision=args.revision,
                                model_kwargs={"dtype": args.model_dtype})
    try:
        index, chunk_ids, max_tokens, encode_seconds = build_index(corpus_path, model, args.batch_size)
    except ValueError as error:
        parser.error(str(error))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(paths["index.faiss"]))
    paths["chunk_ids.json"].write_text(json.dumps(chunk_ids) + "\n", encoding="utf-8")

    result = {
        "schema_version": 1, "dataset": manifest["dataset"], "split": manifest["split"],
        "corpus_sha256": corpus_hash, "model": args.model, "device": str(model.device),
        "max_seq_length": model.max_seq_length, "max_chunk_tokens": max_tokens,
        "embedding_dim": index.d, "similarity": "cosine (IndexFlatIP, normalized)",
        "counts": {"chunks": len(chunk_ids)}, "encode_seconds": round(encode_seconds, 1),
        "batch_size": args.batch_size,
        "model_dtype": args.model_dtype,
        "model_revision": model_revision(model),
        "output_sha256": {name: sha256(paths[name]) for name in ("index.faiss", "chunk_ids.json")},
    }
    paths["dense_index_manifest.json"].write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
