# Task L1: tile-based Bmax–Otsu thresholding

## Goal and valid input
Write a complete Python program `solution.py` that reads `input.json` from the current working directory and writes `result.json` to the same directory. Implement tile-based Bmax–Otsu thresholding on histograms that have already been computed for each tile. No GEE or network access.

`input.json` contains:
- `bin_edges`: B+1 strictly increasing finite numbers (B ≥ 1), shared by every tile.
- `tiles`: a non-empty list. Each tile has `counts` (B non-negative finite numbers; fractional counts are permitted), `valid_pixels` and `tile_pixels` (integers with 0 ≤ valid_pixels ≤ tile_pixels and tile_pixels > 0). The counts cover only valid pixels whose values fall inside the histogram range, so they may sum to less than `valid_pixels`.
- `bmax_cutoff`: a number strictly between 0 and 1.
- `threshold_range`: [lo, hi] with lo ≤ hi.

## Required calculation
Use bin centres x_i = (edge_i + edge_(i+1)) / 2. The candidate splits are s = 0 … B−2 whose threshold edge_(s+1) satisfies lo ≤ edge_(s+1) ≤ hi (inclusive). For a split s, class 0 is bins 0..s and class 1 is bins s+1..B−1 (all bins, not only those inside the range).

For one histogram, define the normalised between-class variance of a candidate split as
η(s) = P0 · P1 · (m0 − m1)² / σT²,
where P0 and P1 are the count shares of the two classes, m0 and m1 their count-weighted means, and σT² the population variance of the whole histogram (all B bins, no sample correction). A candidate is undefined if either class has total count 0. The whole histogram has undefined η if its total count is 0 or fewer than two of its bins have a positive count (σT² is then exactly zero; apply this rule directly rather than testing a floating-point variance against zero).

1. **Eligibility.** A tile is eligible if 2 · valid_pixels ≥ tile_pixels (at least half of its pixels are valid).
2. **Bmax.** For each eligible tile, Bmax is the maximum of η(s) over its defined candidate splits. Bmax is null for an ineligible tile, for a tile whose η is undefined, and for a tile with no defined candidate.
3. **Selection.** A tile is selected if its Bmax is not null and Bmax > `bmax_cutoff` (strictly greater).
4. **Pooling.** Add the counts of all selected tiles bin by bin to form one pooled histogram. Do not average per-tile thresholds.
5. **Otsu split.** On the pooled histogram, choose the candidate split that maximises η(s). Choose the smallest s with η(s) ≥ η_max − 1e−12. Return threshold = bin_edges[s+1] and criterion = η(s). This explicit index is the last bin of class 0, not the first bin of class 1.

If no tile is selected, the status is `NO_BIMODAL_TILE`.

## Output contract
Write UTF-8 JSON with exactly the fields `status`, `tile_bmax`, `selected_tiles`, `split_index`, `threshold` and `criterion`.
- `tile_bmax`: one entry per input tile, in input order: the Bmax value or null.
- `selected_tiles`: the zero-based indices of the selected tiles in ascending order, as JSON integers.
- `OK`: `split_index` is the zero-based selected split s as a JSON integer (not 2.0), `threshold` = bin_edges[s+1] and `criterion` = η(s).
- `NO_BIMODAL_TILE`: `tile_bmax` as above, `selected_tiles` = [], and the three split fields null.

Never write NaN or Infinity. Convert NumPy scalars to plain Python int, float or None before writing JSON. These structured outcomes exit with code 0; unexpected crashes are execution failures.

## Public checks
1. A bin-edge list 0, 1, …, 8 with threshold_range [1, 7], one bimodal tile and one unimodal tile: return `OK`, selected_tiles = [0], split_index = 2 and threshold = 3.
2. A single unimodal tile: return `NO_BIMODAL_TILE` with selected_tiles = [].
3. The JSON schema is checked, and threshold = bin_edges[split_index + 1] for `OK`.

Passing public checks is not proof of algorithmic correctness.

## Execution and numerical acceptance
Use only the Python standard library and NumPy. Return one complete Python code block. The runner permits 60 seconds of total program execution per version across its assigned checks. Status, selected tiles, null entries and split must match exactly; Bmax absolute tolerance is 1e−9, threshold absolute tolerance 1e−12 and criterion absolute tolerance 1e−9 on the fixed evaluation inputs.

## Optional robustness contract
A separate robustness check may supply incompatible array lengths, a negative count, or valid_pixels greater than tile_pixels. For these, write `status` = `INVALID_INPUT` with all other fields null and exit code 0. These checks are reported separately and do not affect strict algorithmic success.
