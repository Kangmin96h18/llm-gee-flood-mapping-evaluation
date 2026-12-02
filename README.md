# Evaluating LLM agents for flood mapping on Google Earth Engine

This repository accompanies Kangmin Li’s master’s thesis *Evaluating Large Language Model Agents for Flood Mapping on Google Earth Engine: A Case Study of Hurricane Harvey in the Houston Region, Texas* (University of Southern California, 2026). It contains the experiment’s model identifiers, prompts, task cards, scoring code, recovered candidate programs and per-run results. The study tested whether agents could implement specified Sentinel-1 flood-mapping methods and then design a method of their own.

## Experiment

| Round | Task | Recorded outcome |
| --- | --- | --- |
| A | Five models used six prompt settings to solve numerical-core and complete-workflow tasks for three specified methods. The geospatial tasks used Harris County. | 339 of 360 runs passed automated checks. Of those, 301 passed method review. Eight configurations advanced. |
| B | The eight configurations repeated the numerical tasks and implemented the three complete workflows in Liberty and Galveston counties. | 211 of 216 runs passed automated checks. Of those, 199 passed method review. Four configurations passed all 27 of their runs and advanced. |
| C | The agents chose their own mapping methods in Harris County. Removing worked examples made the two eligible GPT Fixed configurations equivalent, leaving three configurations. | Of 15 runs, 13 submitted a final program and 10 delivered a scored map. A separate Harris robustness test recorded 48 decisions. |

In A and B, the evaluator assembled a system instruction, task card, parameter file and the worked examples for the assigned setting. A Fixed agent submitted a program. A ReAct agent could also read the visible workspace and query Earth Engine through the permitted tools. The evaluator retained attempted versions, public-check feedback and the final disposition for each run.

**Phase 1, automated checks.** Programs underwent applicable public checks, comparison with a verified reference implementation, hidden numerical tests and a data-flow check. These checks tested outputs as well as whether required calculations reached the final result.

**Phase 2, method review.** A reviewer read the program against the specified method rules. An AI assistant prepared a preliminary assessment, and the author made the final decision. Strict success required both phases. In C, the independent EMS reference supplied the map-accuracy outcome. The main F1 comparison used known EMS labels inside the county after removing permanent water. Unknown predictions on reference flood pixels enter the conservative F1 denominator.

## Models and run dates

The names and version identifiers below reproduce thesis Table 4. Every model was accessed through OpenRouter. Dates are the dates of recorded requests in Los Angeles in 2026. Provider routes and generation parameters are in the [pinned configuration](config/models_main_pinned.json). Its sixth entry is an unused alternate.

| Thesis name | Developer | Registered model version | A | B | C mapping | Harris robustness |
| --- | --- | --- | --- | --- | --- | --- |
| GPT | OpenAI | `gpt-6.1-sol` | Oct 28–30 | Oct 31–Nov 1 | Nov 1 | Nov 7 |
| Claude | Anthropic | `claude-sonnet-5.5` | Oct 28–30 | Oct 31–Nov 1 | — | — |
| Gemini | Google | `gemini-4-argon` | Oct 28–30 | Oct 31–Nov 1 | Nov 1 | Nov 7 |
| Qwen | Alibaba | `qwen3.8-max-prime` | Oct 28–30 | Oct 31–Nov 1 | — | — |
| DeepSeek | DeepSeek | `deepseek-v4.1-flash-1017` | Oct 28–30 | — | — | — |

## Files

| Path | Contents |
| --- | --- |
| [floodeval](floodeval/) | Evaluation framework, program extraction, reference comparisons, data-flow checks and map metrics. |
| [prompts](prompts/) | Six formal A/B settings, the initial C mapping requests and the Harris robustness instructions for each case and setting. |
| [tasks](tasks/) and [examples](examples/) | Agent-visible task cards, parameters, public helpers and worked examples. The Harris C packet is in `tasks/round_c_harris/`. |
| [evaluator_only](evaluator_only/) | Numerical hidden tests, registered reference solutions, alternative implementations and method-review rules. This was evaluator-side material during the experiments. |
| [config](config/), [registration](registration/) and [AMENDMENTS.md](AMENDMENTS.md) | Frozen identifiers, public copy of the data register, its release checksum, the original register’s fingerprint, the original framework overview and subsequent protocol decisions. Private asset references and workstation paths have been replaced in public copies. |
| [runs](runs/README.md) | A/B/C program versions, per-run grades, outcome tables, supplementary formal attempts and the Harris robustness decisions. |
| [human_harris](human_harris/) | The analyst’s B48 implementations of KI, BO and CD, using Sentinel-1 and a county mask. B48 identifies the version used for the thesis. |
| [analysis/k_sensitivity](analysis/k_sensitivity/) | CD threshold sweep and its result table, including the registered value and sensitivity results. |
| [figures](figures/) | Plotting scripts for the thesis revision. The map scripts take locally supplied rasters. Reproduction of the existing artwork also uses the author’s archived vector masters. |
| [scripts](scripts/) and [tests](tests/) | Reader commands, supporting checks and evaluator tests. |

## Reproduction

Run commands from the repository root in Python 3.11 or later. The cohort tables can be read with the Python standard library. For array-based checks and map scoring, install NumPy and rasterio. The Earth Engine framework uses `earthengine-api` and its Google authentication dependency. Figure rendering also uses Matplotlib, Pillow, lxml and Inkscape with Times New Roman installed.

```shell
python -m pip install numpy rasterio earthengine-api
python -m unittest tests.test_gt_metrics tests.test_gt_selection tests.test_core
python scripts/replay_results.py
```

To reconstruct an initial formal request, use its run ID from a round’s results table. The following examples rebuild a Round B Galveston prompt and grade an archived Round A numerical program against the public and hidden fixtures. Both operate offline.

```shell
python scripts/replay_formal.py prompt round_b B__L2_harvey_galveston_ki__C-OA__P4__r1 --output initial_request.json
python scripts/replay_formal.py grade-l1 round_a A_remaining__L1_kittler_main__C-OA__P1__r1
```

To recompute conservative F1 from separately obtained Harris rasters, supply the registered EMS labels, domain masks and a prediction. This command verifies the grid and the assessed pixels before scoring. It accepts multiple named predictions.

```shell
python scripts/score_map.py --labels labels.tif --domains input_domains.npz --prediction Specified_CD cd/flood.tif
```

For the CD threshold experiment, prepare the window inputs from the registered image identifiers and matching reference labels. Set `FLOOD_WINDOW_ROOT` to the directory holding the `harvey_w0` window in the registered layout, then run the following command. The CSV in the repository records the original results.

```shell
python analysis/k_sensitivity/cd_k_sweep.py harvey_w0 --output sweep_results.json
```

For the human comparison, obtain the original-grid Harris county mask, install the dependencies in `human_harris/requirements.txt`, and use the preparation command below. It checks the original pixel fingerprint and creates the local validation inputs. Authenticate your Earth Engine project with `earthengine authenticate`. Upload the resulting image as a one-band asset named `b1` with SAMPLE pyramiding. Set `EARTH_ENGINE_PROJECT`, `HARRIS_COUNTY_ID` and `HARRIS_REQUESTED_COUNTY_ID` for that project and asset before running the human method.

```shell
python -m pip install -r human_harris/requirements.txt
python scripts/prepare_harris_county.py input_domains.npz --asset projects/YOUR_EE_PROJECT/assets/harris_w0 --geotiff harris_w0.tif
python human_harris/run_harris.py --method ALL
```

Fresh live agent mapping requires the researcher’s own Earth Engine account, registered Cloud project, county assets and an API credential for the model provider. The original study used OpenRouter. Set credentials in your own environment. The archived identifiers and prompts specify what the agents saw. Independent reruns can produce different programs, and provider availability may change. The original batch launchers used private author-side workspaces. The Round C agent helper checks the grid, band, update time and identity of the original parent county asset. A new end-to-end run requires an equivalent parent asset, corresponding reference inputs and a locally configured launcher. The `floodeval run` command belongs to the earlier pilot interface. Use the formal replay commands above to inspect the published runs.

The run tables distinguish a missing map, an attempted version that yielded no program, and an evaluated program that failed a check. Four separate supplementary archives were prepared for the available sanitized messages, tool events and logs. The Git tree contains programs, grades and summaries. The frozen controller workspaces, raw HTTP authentication material, third-party rasters and the author’s local figure masters are outside this distribution. The exact sealed Round C controller is unavailable here. The public metrics code implements the stated conservative score from classified counts and unknown reference-flood pixels. See the [record coverage notes](runs/README.md).

## Data sources and attribution

County geometry and raster inputs must be obtained separately. The historical L3 task card names a local polygon file in EPSG:5070. The formal Harris tasks use the registered county mask instead. The county data source is listed below.

- **Sentinel-1.** Use the Copernicus Sentinel-1 GRD collection in Earth Engine, `COPERNICUS/S1_GRD`. The public Harris packet gives the exact pre-event and post-event scene IDs for August 18 and 30, 2017. Credit the European Union, ESA and Copernicus and identify the acquisition year and processing when publishing derived maps. The collection page links to the Sentinel data terms. [Sentinel-1 GRD collection](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S1_GRD)
- **Flood reference.** Download the vector package for activation EMSR229, Houston AOI, Delineation Monitoring 01 v1. The Harris label identifier is `EMSR229_01HOUSTON_01DELINEATION_MONIT01_v1`. The register identifies the products for other windows. Cite Copernicus Emergency Management Service (© 2017 European Union), activation EMSR229, the named AOI and product. [EMSR229 products](https://mapping.emergency.copernicus.eu/activations/EMSR229/) · [Attribution guidance](https://mapping.emergency.copernicus.eu/about/citation-guidelines/) · [CEMS use terms](https://mapping.emergency.copernicus.eu/terms-and-conditions/)
- **Permanent water.** Retrieve the 2016 `waterClass` band from `JRC/GSW1_4/YearlyHistory` and the registered observation metadata. Class 3 defines permanent water. Credit EC JRC/Google and cite Pekel, Cottam, Gorelick and Belward (2016). The catalog describes reuse and map attribution. [JRC yearly water history](https://developers.google.com/earth-engine/datasets/catalog/JRC_GSW1_4_YearlyHistory) · [Dataset paper](https://doi.org/10.1038/nature20584)
- **County boundaries.** Retrieve Harris, Liberty and Galveston from the U.S. Census Bureau’s 2018 TIGER/Line county boundaries and use the frozen 10 m grid and county mask checks in the register. Credit the U.S. Census Bureau, 2018 TIGER/Line. [County dataset and terms](https://developers.google.com/earth-engine/datasets/catalog/TIGER_2018_Counties)

## License

The project code is released under the [MIT License](LICENSE). The Refined Lee adaptation retains its original [copyright notice](human_harris/THIRD_PARTY_NOTICES.txt). The source datasets are distributed by their respective providers under the terms linked above.
