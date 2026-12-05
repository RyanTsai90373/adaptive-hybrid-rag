import json
import sys
import tempfile
import unittest
import os
from pathlib import Path

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from build_dense_index import build_index


class Model:
    max_seq_length = 3
    def __init__(self):
        self.batch_lengths = []
    def tokenizer(self, text, truncation=False):
        return {'input_ids': text.split()}
    def encode(self, texts, **kwargs):
        self.batch_lengths.append(len(texts))
        return np.array([[float(text.split()[0]), 1] for text in texts], dtype=np.float32)


class DenseBatchingTest(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('RUN_LOCAL_BGE_SMOKE') == '1', 'optional local BGE-M3 smoke test')
    def test_local_bge(self):
        from sentence_transformers import SentenceTransformer
        source = Path(__file__).resolve().parents[1] / 'data/processed/scifact/train/corpus.jsonl'
        with tempfile.TemporaryDirectory() as tmp, source.open() as f:
            path = Path(tmp) / 'sample.jsonl'
            path.write_text(''.join(next(f) for _ in range(3)))
            model = SentenceTransformer('BAAI/bge-m3', device=os.environ.get('BGE_DEVICE', 'cpu'), model_kwargs={'dtype': os.environ.get('BGE_DTYPE', 'float32')})
            index, ids, _, _ = build_index(path, model, 1)
            self.assertEqual(index.ntotal, 3)
            self.assertEqual(len(ids), 3)
            self.assertEqual(index.d, 1024)

    def test_incremental_order_and_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'corpus.jsonl'
            path.write_text(''.join(json.dumps({'chunk_id': str(i), 'text': str(i)})+'\n' for i in range(1, 6)))
            model = Model()
            index, ids, maximum, _ = build_index(path, model, 2)
            self.assertEqual(model.batch_lengths, [2, 2, 1])
            self.assertEqual(ids, ['1','2','3','4','5'])
            self.assertEqual(maximum, 1)
            scores, neighbors = index.search(np.array([[1., 0.]], dtype=np.float32), 5)
            self.assertEqual(neighbors.tolist(), [[4,3,2,1,0]])
            self.assertEqual(scores.tolist(), [[5.,4.,3.,2.,1.]])

    def test_refuses_overlong_chunk(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'corpus.jsonl'
            path.write_text(json.dumps({'chunk_id':'x', 'text':'1 2 3 4'})+'\n')
            with self.assertRaisesRegex(ValueError, 'exceeds'):
                build_index(path, Model(), 1)
