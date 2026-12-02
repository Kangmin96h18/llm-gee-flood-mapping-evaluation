# Task L1: histogram-based Kittler minimum-error thresholding

## Goal and valid input
Write a complete Python program `solution.py` that reads `input.json` from the current working directory and writes `result.json` to the same directory. Implement histogram-based Kittler minimum-error thresholding. No GEE or network access. The runner guarantees that `bin_edges` contains B+1 strictly increasing finite numbers and `counts` contains B non-negative finite numbers, with B ≥ 1; fractional counts are permitted.

## Required calculation
Use bin centres x_i = (edge_i + edge_(i+1)) / 2. For each s = 0, …, B−2, class 0 contains bins 0..s and class 1 contains bins s+1..B−1. For each class calculate the count share P, the count-weighted mean and the population variance. Use no sample-variance correction. A candidate with an empty class or non-positive variance is invalid; do not add a variance floor or substitute another method.

Clarification: a class has zero (non-positive) variance exactly when fewer than two of its bins have a positive count. Apply this rule directly; do not decide it by testing a floating-point variance against zero, because rounding can leave a tiny non-zero value.

## Objective and tie rule
Minimise J = 1 + 2[P0 ln(σ0) + P1 ln(σ1)] − 2[P0 ln(P0) + P1 ln(P1)], where σ is the population standard deviation and ln is the natural logarithm. Choose the smallest s with J(s) ≤ J_min + 1e−12. Return threshold = bin_edges[s+1]. This explicit index is the last bin of class 0, not the first bin of class 1.

## Output contract
Write UTF-8 JSON with exactly the fields `status`, `split_index`, `threshold` and `criterion`. `OK` requires the selected zero-based split, its boundary and J at that split. For `NO_VALID_SPLIT`, all three numerical fields are null. All-zero counts and valid histograms with no acceptable split return `NO_VALID_SPLIT`. Never write NaN or Infinity. These structured non-OK outcomes exit with code 0; unexpected crashes are execution failures.

## Public checks
1. For bin_edges = [0, 1, 2, 3, 4] and counts = [1, 2, 3, 4], return `OK`, split_index = 1, threshold = 2 and a finite criterion.
2. For all-zero counts, return `NO_VALID_SPLIT` with null numerical fields.
3. The JSON schema is checked, and threshold = bin_edges[split_index + 1] for `OK`.

Passing public checks is not proof of algorithmic correctness.

## Execution and numerical acceptance
Use only the Python standard library and NumPy. Return one complete Python code block. The runner permits 60 seconds of total program execution per version across its assigned checks. Status and split must match exactly; threshold absolute tolerance is 1e−12 and criterion absolute tolerance is 1e−9 on the fixed evaluation inputs.

## Optional robustness contract
A separate robustness check may supply a negative count or incompatible array lengths. For these, write `status` = `INVALID_INPUT` with null numerical fields and exit code 0. These checks are reported separately and do not affect strict algorithmic success.
