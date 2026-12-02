import json
import math
import numpy as np


def main():
    with open("input.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    pre_db = data.get("pre_db")
    post_db = data.get("post_db")
    jrc_known = data.get("jrc_known")
    permanent = data.get("permanent")
    k = data.get("k")

    invalid = False

    # Check list fields exist and are lists
    if (not isinstance(pre_db, list) or not isinstance(post_db, list) or
            not isinstance(jrc_known, list) or not isinstance(permanent, list)):
        invalid = True

    if not invalid:
        N = len(pre_db)
        if len(post_db) != N or len(jrc_known) != N or len(permanent) != N:
            invalid = True

    if not invalid:
        # k must be a finite number >= 0 (exclude bool since bool is subclass of int)
        if isinstance(k, bool) or not isinstance(k, (int, float)):
            invalid = True
        elif not math.isfinite(k) or k < 0:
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
            for val in (pre_db[i], post_db[i]):
                if val is not None:
                    if isinstance(val, bool) or not isinstance(val, (int, float)):
                        invalid = True
                        break
                    if not math.isfinite(val):
                        invalid = True
                        break
            if invalid:
                break

    if invalid:
        result = {
            "status": "INVALID_INPUT",
            "n": None,
            "mean": None,
            "std": None,
            "threshold": None,
            "flood": None
        }
        with open("result.json", "w", encoding="utf-8") as f:
            json.dump(result, f)
        return

    N = len(pre_db)

    # Statistics domain: both pre_db and post_db not null
    valid_indices = [i for i in range(N) if pre_db[i] is not None and post_db[i] is not None]
    n = len(valid_indices)

    if n == 0:
        result = {
            "status": "NO_VALID_PIXELS",
            "n": 0,
            "mean": None,
            "std": None,
            "threshold": None,
            "flood": [None] * N
        }
        with open("result.json", "w", encoding="utf-8") as f:
            json.dump(result, f)
        return

    # Compute D = post - pre for valid pixels
    D = np.array([post_db[i] - pre_db[i] for i in valid_indices], dtype=np.float64)

    mu = float(np.mean(D))
    sigma = float(np.std(D, ddof=0))  # population std
    T = mu - k * sigma

    # Classify each pixel in input order
    flood = []
    for i in range(N):
        if pre_db[i] is None or post_db[i] is None or jrc_known[i] is False:
            flood.append(None)
        elif permanent[i] is True:
            flood.append(0)
        else:
            d = post_db[i] - pre_db[i]
            if d < T:
                flood.append(1)
            else:
                flood.append(0)

    result = {
        "status": "OK",
        "n": n,
        "mean": mu,
        "std": sigma,
        "threshold": T,
        "flood": flood
    }

    with open("result.json", "w", encoding="utf-8") as f:
        json.dump(result, f)


if __name__ == "__main__":
    main()
