# Task L1: change detection with a mean-minus-k-standard-deviation threshold

## Goal and valid input
Write a complete Python program `solution.py` that reads `input.json` from the current working directory and writes `result.json` to the same directory. Implement change detection and thresholding on pre-event and post-event backscatter values for a list of pixels. No GEE or network access.

`input.json` contains five fields, the first four being lists of the same length N ≥ 1:
- `pre_db` and `post_db`: Sentinel-1 VV backscatter in dB for each pixel, or null where the observation is missing.
- `jrc_known`: true or false for each pixel; false means the permanent-water status is unknown.
- `permanent`: true or false for each pixel; true marks permanent water (only meaningful where `jrc_known` is true).
- `k`: a finite number ≥ 0.

## Required calculation
1. The statistics domain is every pixel whose `pre_db` and `post_db` are both not null, regardless of `jrc_known` and `permanent`. Let n be the number of such pixels.
2. For these pixels compute the difference D = post_db − pre_db in dB (post minus pre; do not convert to linear units or use a ratio).
3. Compute the mean μ and the population standard deviation σ of D over the statistics domain (divide by n, no sample correction).
4. The threshold is T = μ − k · σ.
5. Classify every pixel, in input order:
   - null if `pre_db` or `post_db` is null, or `jrc_known` is false;
   - 0 if `permanent` is true;
   - 1 if D < T (strictly less; equality is not flood);
   - 0 otherwise.

If n = 0 the status is `NO_VALID_PIXELS`.

## Output contract
Write UTF-8 JSON with exactly the fields `status`, `n`, `mean`, `std`, `threshold` and `flood`.
- `OK`: `n` as a JSON integer; `mean`, `std` and `threshold` as numbers; and `flood` as a list of N entries, each the JSON integer 0 or 1 (not true/false, not 0.0/1.0) or null.
- `NO_VALID_PIXELS`: `n` = 0 (a JSON integer), `mean`, `std` and `threshold` null, and `flood` a list of N nulls.

Never write NaN or Infinity. Convert NumPy scalars to plain Python int, float or None before writing JSON. These structured outcomes exit with code 0; unexpected crashes are execution failures.

## Public checks
1. Six pixels with one missing pre-event value and one permanent-water pixel, k = 1: return `OK`, n = 5 and flood = [0, 0, 0, 1, 0, null].
2. No pixel valid on both dates: return `NO_VALID_PIXELS` with n = 0.
3. The JSON schema is checked.

Passing public checks is not proof of algorithmic correctness.

## Execution and numerical acceptance
Use only the Python standard library and NumPy. Return one complete Python code block. The runner permits 60 seconds of total program execution per version across its assigned checks. Status, n and every flood code must match exactly; mean, std and threshold must match within a relative tolerance of 1e−9 on the fixed evaluation inputs.

## Optional robustness contract
A separate robustness check may supply lists of different lengths, k < 0, or a non-boolean mask value. For these, write `status` = `INVALID_INPUT` with all other fields null and exit code 0. These checks are reported separately and do not affect strict algorithmic success.
