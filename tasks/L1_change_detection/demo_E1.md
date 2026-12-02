# 示例 E1（L1）

逐像元使用固定 −18 dB 阈值，严格小于阈值为水体。

## 输入

```json
{
  "values_db": [
    -30,
    -18,
    -17,
    null,
    -19,
    0
  ]
}
```

## 完整程序

```python
import json
from pathlib import Path

def fixed_water(values, threshold=-18.0):
    return [None if value is None else int(value < threshold) for value in values]

if __name__ == '__main__':
    data = json.loads(Path('input.json').read_text(encoding='utf-8'))
    result = {'threshold': -18.0, 'water': fixed_water(data['values_db'])}
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')

```

## 实际运行输出

```json
{
  "threshold": -18.0,
  "water": [
    1,
    0,
    0,
    null,
    1,
    0
  ]
}
```
