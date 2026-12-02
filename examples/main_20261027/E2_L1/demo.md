# 示例 E2（L1）

使用固定直方图的第10百分位：累计计数首次达到总数的0.10时，取该箱的上边界；空直方图无阈值。

## 输入

```json
{
  "counts": [
    1,
    0,
    9
  ],
  "bin_edges": [
    -40,
    -30,
    -20,
    10
  ]
}
```

## 完整程序

```python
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

```

## 实际运行输出

```json
{
  "status": "OK",
  "percentile": 0.1,
  "threshold": -30.0
}
```
