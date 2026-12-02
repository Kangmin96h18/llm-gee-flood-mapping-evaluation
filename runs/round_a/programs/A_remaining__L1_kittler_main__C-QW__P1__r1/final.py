import json
import math
import sys

def main():
    try:
        with open('input.json', 'r', encoding='utf-8') as f:
            data = json.load(f)
    except Exception:
        result = {"status": "INVALID_INPUT", "split_index": None, "threshold": None, "criterion": None}
        with open('result.json', 'w', encoding='utf-8') as f:
            json.dump(result, f)
        sys.exit(0)

    # Validate input
    try:
        bin_edges = data['bin_edges']
        counts = data['counts']

        if not isinstance(bin_edges, list) or not isinstance(counts, list):
            raise ValueError("Invalid input")

        B = len(counts)
        if len(bin_edges) != B + 1:
            raise ValueError("Incompatible lengths")

        if B < 1:
            raise ValueError("B must be >= 1")

        for i in range(len(bin_edges)):
            v = bin_edges[i]
            if not isinstance(v, (int, float)) or not math.isfinite(v):
                raise ValueError("Non-finite or non-numeric bin edge")
        for i in range(len(bin_edges) - 1):
            if bin_edges[i] >= bin_edges[i + 1]:
                raise ValueError("Bin edges not strictly increasing")

        for i in range(B):
            v = counts[i]
            if not isinstance(v, (int, float)) or not math.isfinite(v):
                raise ValueError("Non-finite or non-numeric count")
            if v < 0:
                raise ValueError("Negative count")
    except (KeyError, TypeError, ValueError, IndexError):
        result = {"status": "INVALID_INPUT", "split_index": None, "threshold": None, "criterion": None}
        with open('result.json', 'w', encoding='utf-8') as f:
            json.dump(result, f)
        sys.exit(0)

    # Compute bin centres
    centres = [(bin_edges[i] + bin_edges[i + 1]) / 2.0 for i in range(B)]

    total_count = sum(counts)

    # All-zero counts or B < 2 means no valid split
    if total_count == 0 or B < 2:
        result = {"status": "NO_VALID_SPLIT", "split_index": None, "threshold": None, "criterion": None}
        with open('result.json', 'w', encoding='utf-8') as f:
            json.dump(result, f)
        sys.exit(0)

    # Evaluate all candidate splits
    J_values = {}

    for s in range(B - 1):
        # Class 0: bins 0..s, Class 1: bins s+1..B-1
        pos_count_0 = 0
        pos_count_1 = 0
        for i in range(s + 1):
            if counts[i] > 0:
                pos_count_0 += 1
        for i in range(s + 1, B):
            if counts[i] > 0:
                pos_count_1 += 1

        # Need at least 2 positive-count bins in each class for positive variance
        if pos_count_0 < 2 or pos_count_1 < 2:
            continue

        sum0 = 0.0
        sum1 = 0.0
        for i in range(s + 1):
            sum0 += counts[i]
        for i in range(s + 1, B):
            sum1 += counts[i]

        if sum0 <= 0 or sum1 <= 0:
            continue

        P0 = sum0 / total_count
        P1 = sum1 / total_count

        # Weighted means
        mean0 = 0.0
        for i in range(s + 1):
            mean0 += counts[i] * centres[i]
        mean0 /= sum0

        mean1 = 0.0
        for i in range(s + 1, B):
            mean1 += counts[i] * centres[i]
        mean1 /= sum1

        # Population variance
        var0 = 0.0
        for i in range(s + 1):
            d = centres[i] - mean0
            var0 += counts[i] * d * d
        var0 /= sum0

        var1 = 0.0
        for i in range(s + 1, B):
            d = centres[i] - mean1
            var1 += counts[i] * d * d
        var1 /= sum1

        if var0 <= 0 or var1 <= 0:
            continue

        sigma0 = math.sqrt(var0)
        sigma1 = math.sqrt(var1)

        J = 1.0 + 2.0 * (P0 * math.log(sigma0) + P1 * math.log(sigma1)) \
                - 2.0 * (P0 * math.log(P0) + P1 * math.log(P1))

        J_values[s] = J

    if not J_values:
        result = {"status": "NO_VALID_SPLIT", "split_index": None, "threshold": None, "criterion": None}
    else:
        J_min = min(J_values.values())
        # Choose smallest s with J(s) <= J_min + 1e-12
        best_s = None
        best_J = None
        for s in range(B - 1):
            if s in J_values and J_values[s] <= J_min + 1e-12:
                best_s = s
                best_J = J_values[s]
                break
        result = {"status": "OK", "split_index": best_s, "threshold": bin_edges[best_s + 1], "criterion": best_J}

    with open('result.json', 'w', encoding='utf-8') as f:
        json.dump(result, f)

    sys.exit(0)

if __name__ == '__main__':
    main()
