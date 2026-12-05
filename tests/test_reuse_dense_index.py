import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/reuse_dense_index.py'

class ReuseTest(unittest.TestCase):
    def test_requires_identical_corpus_and_preserves_source_split(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source = root / 'source'; source.mkdir()
            processed = root / 'data'; processed.mkdir()
            (source / 'index.faiss').write_bytes(b'index')
            (source / 'chunk_ids.json').write_bytes(b'ids')
            (processed / 'corpus.jsonl').write_bytes(b'corpus')
            digest = lambda b: hashlib.sha256(b).hexdigest()
            manifest = {'dataset':'scifact', 'split':'train', 'corpus_sha256':digest(b'corpus'), 'output_sha256': {'index.faiss':digest(b'index'), 'chunk_ids.json':digest(b'ids')}}
            (source / 'dense_index_manifest.json').write_text(json.dumps(manifest))
            (processed / 'manifest.json').write_text(json.dumps({'dataset':'scifact','split':'test','output_sha256':{'corpus.jsonl':digest(b'corpus')}}))
            output = root / 'out'
            cmd = [sys.executable,str(SCRIPT),'--source-index',str(source),'--processed-dir',str(processed),'--output-dir',str(output)]
            subprocess.run(cmd, check=True, capture_output=True)
            result = json.loads((output / 'dense_index_manifest.json').read_text())
            self.assertEqual((result['source_split'], result['split']), ('train', 'test'))
            (processed / 'corpus.jsonl').write_bytes(b'different')
            other = root / 'bad'
            cmd[-1] = str(other)
            self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)
            self.assertFalse(other.exists())
