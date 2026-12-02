import json
import numpy as np
import sys

def write_result(result):
    with open('result.json', 'w', encoding='utf-8') as f:
        json.dump(result, f)
    sys.exit(0)

def main():
    # Read input
    try:
        with open('input.json', 'r', encoding='utf-8') as f:
            data = json.load(f)
    except Exception:
        write_result({
            "status": "INVALID_INPUT",
            "n": None, "mean": None, "std": None, "threshold": None, "flood": None
        })

    # Extract fields
    try:
        pre_db = data['pre_db']
        post_db = data['post_db']
        jrc_known = data['jrc_known']
        permanent = data['permanent']
        k = data['k']
    except (KeyError, TypeError):
        write_result({
            "status": "INVALID_INPUT",
            "n": None, "mean": None, "std": None, "threshold": None, "flood": None
        })

    # Validate types
    invalid = False

    if not isinstance(pre_db, list) or not isinstance(post_db, list) or \
       not isinstance(jrc_known, list) or not isinstance(permanent, list):
        invalid = True

    if not invalid:
        N = len(pre_db)
        if len(post_db) != N or len(jrc_known) != N or len(permanent) != N:
            invalid = True

    if not invalid:
        # k must be a finite number >= 0, not a bool
        if isinstance(k, bool):
            invalid = True
        elif not isinstance(k, (int, float)):
            invalid = True
        elif k < 0:
            invalid = True
        elif np.isnan(k) or np.isinf(k):
            invalid = True

    if not invalid:
        for i in range(N):
            if not isinstance(jrc_known[i], bool):
                invalid = True
                break
            if not isinstance(permanent[i], bool):
                invalid = True
                break

    if not invalid:
        for i in range(N):
            v = pre_db[i]
            if v is not None:
                if isinstance(v, bool) or not isinstance(v, (int, float)):
                    invalid = True
                    break
                if np.isnan(v) or np.isinf(v):
                    invalid = True
                    break
            v = post_db[i]
            if v is not None:
                if isinstance(v, bool) or not isinstance(v, (int, float)):
                    invalid = True
                    break
                if np.isnan(v) or np.isinf(v):
                    invalid = True
                    break

    if invalid:
        write_result({
            "status": "INVALID_INPUT",
            "n": None, "mean": None, "std": None, "threshold": None, "flood": None
        })

    N = len(pre_db)

    # Statistics domain: both pre_db and post_db not null
    valid_indices = []
    for i in range(N):
        if pre_db[i] is not None and post_db[i] is not None:
            valid_indices.append(i)

    n = len(valid_indices)

    if n == 0:
        write_result({
            "status": "NO_VALID_PIXELS",
            "n": 0,
            "mean": None,
            "std": None,
            "threshold": None,
            "flood": [None] * N
        })

    # Compute D = post_db - pre_db for valid pixels
    D = np.array([float(post_db[i]) - float(pre_db[i]) for i in valid_indices], dtype=np.float64)

    mu = float(np.mean(D))
    sigma = float(np.std(D, ddof=0))  # population standard deviation
    T = mu - float(k) * sigma

    # Classify each pixel
    flood = []
    for i in range(N):
        if pre_db[i] is None or post_db[i] is None or jrc_known[i] == False:
            flood.append(None)
        elif permanent[i] == True:
            flood.append(0)
        else:
            d = float(post_db[i]) - float(pre_db[i])
            if d < T:
                flood.append(1)
            else:
                flood.append(0)

    result = {
        "status": "OK",
        "n": int(n),
        "mean": mu,
        "std": sigma,
        "threshold": T,
        "flood": flood
    }

    write_result(result)

if __name__ == '__main__':
    main()
