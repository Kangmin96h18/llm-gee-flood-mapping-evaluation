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
