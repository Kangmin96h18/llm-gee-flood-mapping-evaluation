# Formal run records

Each row of a round's `results.csv` represents one planned logical run. The run ID identifies its individual JSON summary and the matching program directory. Round A also records the planned and recorded replicate numbers because the registered B27 replacement assigned one physical run to a different logical replicate.

| Study component | Planned runs | Result | Tables |
| --- | ---: | --- | --- |
| Round A | 360 | 339 passed the automated checks and 301 passed the subsequent method review | [Results](round_a/results.csv) · [Aggregates](round_a/aggregates.csv) |
| Round B | 216 | 211 passed the automated checks and 199 passed the subsequent method review. One automatic verdict remained unresolved. | [Results](round_b/results.csv) · [Aggregates](round_b/aggregates.csv) |
| Round C, Harris County | 15 | 13 runs submitted a final program and 10 delivered a map that qualified for scoring. | [Results](round_c/results.csv) · [Aggregates](round_c/aggregates.csv) |
| Harris robustness test | 48 | All 48 decisions followed the declaration protocol, and 44 matched the registered decision. | [Results](robustness_harris/results.csv) · [Aggregates](robustness_harris/aggregates.csv) |

## Programs and scoring evidence

* `programs/<run ID>/v0.py`, `v1.py` and `v2.py` hold the available versions. The per-run summary lists each attempted version, its extraction status, checks and available checksums. In A and B, `final.py` is a copy of the final evaluated version when that version contained a program. In C, this file is the submitted version. The last generated program is linked separately for every run that produced one.
* `program_inventory.csv` maps source-batch records to public files. It includes executed probe scripts in `probes/`, additional code sent to tools in `response_programs/`, and recoverable model fragments. The `.txt` extension identifies incomplete tool arguments or unextracted response text. Round A's `supplementary/` directory preserves a program from the superseded first-batch attempt.
* `summaries/<run ID>.json` gives the recorded run budget usage, version evidence and final adjudication. For A and B, use the final phase outcomes to reproduce reported counts. The version evidence also preserves available automatic checks at generation time, before later registered scoring corrections or human review. A blank phase outcome denotes an unavailable verdict.
* The original C scorer recorded several domains. The thesis uses `S1_excl_permanent` for the Harris map comparison. The per-map F1 field is blank for the five runs without a qualifying map. The historical scorer's full domain scores and its zero coding for nondelivery are retained separately in the run summaries. [C score domains](round_c/score_domains.json)
* The Harris robustness protocol requested decision declarations. Its summaries include the model's reason, protocol validity and decision match. The separate descriptive review covers the 12 designated directionality checks. [Registered scores](robustness_harris/registered_scores.json) · [Descriptive review](robustness_harris/descriptive_method_review.json)

## Coverage

The A, B and C version histories contain 416, 236 and 42 attempted versions respectively. They contain 398, 231 and 42 extracted candidate programs. Eighteen A attempts and five B attempts produced no extractable program. The study records have no code checksum for those attempts. Each retained versioned candidate matches its recorded study checksum.

Four separate round archives hold the available sanitized model requests, replies, tool events, transport ledgers and execution logs, including partial sessions and continuations. In Round A the transport ledger contains 746 requests and 742 parsed replies. Twelve additional requests have parsed replies but lack a separately saved raw HTTP response body. The other four lack a parsed reply. The Round B controller stopped during one slot. Its available messages and checksum-matched candidate are preserved, and the final adjudication includes the subsequent evaluator makeup.

The archives preserve message content after removing local identities, private resource identifiers, opaque provider metadata and data-bearing execution payloads. Program versions, summaries and aggregate tables are included in this repository. Raw imagery, map rasters and the private evaluator workspaces are excluded from the release.

