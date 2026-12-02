# 示例 E3（L1）

固定网格逐块统计有效像元数、严格低于 −18 dB 的水体数和水体比例；无有效像元的比例为 null。

## 输入

```json
{
  "values_db": [
    [
      -20,
      -18,
      null,
      -25
    ],
    [
      -19,
      -17,
      -10,
      -18
    ],
    [
      null,
      null,
      -22,
      -20
    ],
    [
      null,
      null,
      -17,
      0
    ]
  ],
  "block_size": 2
}
```

## 完整程序

```python
import json
from pathlib import Path

def block_shares(values, block_size):
    height, width = len(values), len(values[0])
    blocks = []
    for row in range(0, height, block_size):
        for col in range(0, width, block_size):
            samples = [values[r][c]
                       for r in range(row, min(row + block_size, height))
                       for c in range(col, min(col + block_size, width))
                       if values[r][c] is not None]
            water = sum(value < -18.0 for value in samples)
            blocks.append({'tile_index': len(blocks), 'valid_pixels': len(samples),
                           'water_pixels': water,
                           'water_fraction': water / len(samples) if samples else None})
    return blocks

if __name__ == '__main__':
    data = json.loads(Path('input.json').read_text(encoding='utf-8'))
    result = {'threshold': -18.0, 'tiles': block_shares(data['values_db'], data['block_size'])}
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')

```

## 实际运行输出

```json
{
  "threshold": -18.0,
  "tiles": [
    {
      "tile_index": 0,
      "valid_pixels": 4,
      "water_pixels": 2,
      "water_fraction": 0.5
    },
    {
      "tile_index": 1,
      "valid_pixels": 3,
      "water_pixels": 1,
      "water_fraction": 0.3333333333333333
    },
    {
      "tile_index": 2,
      "valid_pixels": 0,
      "water_pixels": 0,
      "water_fraction": null
    },
    {
      "tile_index": 3,
      "valid_pixels": 4,
      "water_pixels": 2,
      "water_fraction": 0.5
    }
  ]
}
```
