"""Summarize per-query timings with a shared nearest-rank estimator."""
import argparse
import json
import math
from pathlib import Path

def summarize(path):
    values = {}
    with path.open() as f:
        for line in f:
            row = json.loads(line)
            q, latency = row['query_id'], row['latency_ms']
            if not isinstance(latency, (int, float)) or isinstance(latency, bool) or not math.isfinite(latency) or latency < 0:
                raise ValueError(f'invalid latency for {q}')
            if q in values and values[q] != latency:
                raise ValueError(f'inconsistent repeated latency for {q}')
            values[q] = latency
    if not values:
        raise ValueError('empty run')
    data = sorted(values.values())
    return {'queries': len(data), 'mean_ms': sum(data)/len(data), 'p50_ms': data[math.ceil(.50*len(data))-1], 'p95_ms': data[math.ceil(.95*len(data))-1], 'estimator': 'nearest-rank'}

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs', nargs='+', type=Path)
    args = p.parse_args()
    print(json.dumps({str(path): summarize(path) for path in args.runs}, indent=2))
