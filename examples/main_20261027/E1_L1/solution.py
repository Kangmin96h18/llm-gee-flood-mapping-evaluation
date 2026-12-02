import json
from pathlib import Path

def fixed_water(values, threshold=-18.0):
    return [None if value is None else int(value < threshold) for value in values]

if __name__ == '__main__':
    data = json.loads(Path('input.json').read_text(encoding='utf-8'))
    result = {'threshold': -18.0, 'water': fixed_water(data['values_db'])}
    Path('result.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')
