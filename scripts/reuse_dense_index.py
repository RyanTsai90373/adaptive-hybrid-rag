"""Copy a dense index for another split only when the searchable corpus is identical."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-index', type=Path, required=True)
    p.add_argument('--processed-dir', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    a = p.parse_args()
    source_path = a.source_index / 'dense_index_manifest.json'
    source = json.loads(source_path.read_text())
    processed = json.loads((a.processed_dir / 'manifest.json').read_text())
    corpus_hash = sha(a.processed_dir / 'corpus.jsonl')
    if source['corpus_sha256'] != corpus_hash or processed['output_sha256']['corpus.jsonl'] != corpus_hash:
        p.error('source index and target corpus checksums differ')
    if source['dataset'] != processed['dataset']:
        p.error('dataset differs')
    for name, expected in source['output_sha256'].items():
        if sha(a.source_index / name) != expected:
            p.error(f'index file {name} does not match source manifest')
    a.output_dir.mkdir(parents=True, exist_ok=False)
    for name in source['output_sha256']:
        shutil.copyfile(a.source_index / name, a.output_dir / name)
    source.update(split=processed['split'], reused_index=True,
                  source_index_manifest_sha256=sha(source_path),
                  source_split=source['split'])
    (a.output_dir / 'dense_index_manifest.json').write_text(json.dumps(source, indent=2) + '\n')
    print(json.dumps({'status': 'reused identical corpus index', 'target_split': processed['split'], 'corpus_sha256': corpus_hash}))

if __name__ == '__main__':
    main()
