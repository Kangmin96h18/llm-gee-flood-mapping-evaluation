import json
from pathlib import Path

def percentile_edge(counts, bin_edges, fraction=0.10):
    total = sum(counts)
    if total == 0:
        return None
    cumulative = 0
    for i, count in enumerate(counts):
        cumulative += count
        if cumulative >= fraction * total:
            return float(bin_edges[i + 1])
    return float(bin_edges[-1])

if __name__ == '__main__':
    data = json.loads(Path('input.json').read_text(encoding='utf-8'))
    threshold = percentile_edge(data['counts'], data['bin_edges'])
    result = {'status': 'OK' if threshold is not None else 'NO_VALID_PIXELS',
              'percentile': 0.10, 'threshold': threshold}
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')
