# Acoustic, VOC, and Multimodal Stress Source Localization in the Internet of Plants

This repository holds the code and dataset for the manuscript *"Acoustic, VOC, and Multimodal Stress Source Localization in the Internet of Plants"*. It contains:
- the physics-based simulation that generated the dataset;
- the greedy-QR agent-plant selection;
- the two-stage localization pipeline;
- every evaluation reported in the paper.

A stressed plant emits both an acoustic signal and volatile organic compounds (VOCs). A subset of plants in the canopy, the *agent plants*, act as passive sensors. The pipeline locates the stressed plant from their readings:
- **Stage 1 (acoustic)** estimates the source by TDOA multilateration.
- **Stage 2 (VOC)** refines it from the VOC plume arrival times.
- A VOC informativeness gate and inverse-variance fusion combine the two.

## Repository layout

```
.
├── code/                       all scripts (run them from this folder)
├── dataset/                    simulated data, see dataset/README.md
│   ├── dataset.h5              52 reference (laminar) scenarios
│   ├── dataset_turbulent.h5    12 turbulent scenarios
│   ├── metadata.csv
│   ├── metadata_turbulent.csv
│   └── LICENSE                 CC BY 4.0
├── figures/
│   ├── agent_plant_selection.json   agent selections for N = 1, 2, 5, 10, 20, 50
│   └── placements/             the alternative placements compared in the paper
├── requirements.txt
├── LICENSE                     MIT (code); dataset/LICENSE is CC BY 4.0
└── README.md
```

The scripts find `../dataset` and `../figures` on their own. Outputs are written to the directory passed with `--out-dir` / `--run-dir`.

## Installation

Python 3.11 is recommended. The results were produced with the package versions pinned in `requirements.txt`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Reproducing the paper

`dataset/` and `figures/agent_plant_selection.json` are included, so the simulation and agent-selection steps are optional.

**1. Main results** (Figs. 3–9; Tables II–VI and IX). These two scripts produce every arrival-time result in the revised paper; use them, not `run_all.sh`, to reproduce the paper. This takes about 2 minutes on a laptop.

```bash
cd code
python 12-PaperExperiments.py --profile full --out-dir ../results/paper
python 13-PaperTables.py --run-dir ../results/paper
```

- `12-PaperExperiments.py` runs a fixed registry of experiments. Each experiment writes its own `results.json` and `records.parquet` (one row per scenario, agent count, method and trial). The run also writes a `run_manifest.json` that records input hashes, settings, seeds, code hashes and the software environment.
- `13-PaperTables.py` writes `analysis/tables.md`, a CSV per table, the figures, `figures.json` (which records each figure was drawn from) and `checks.json` (run consistency checks).

To test the setup on a few scenarios first:

```bash
python 12-PaperExperiments.py --profile smoke --scenarios 4 18 48 1 52 --out-dir ../results/smoke
```

| Experiment | Paper |
|---|---|
| `modality` | Figs. 3–5, Table II |
| `wind_error` | Fig. 6, Table V(a) |
| `onset_threshold`, `acoustic_threshold` | Fig. 7 |
| `radius` | Fig. 8, Table V(b) |
| `toa_noise` | Fig. 9, Table V(c) |
| `toa_bias` | Table IV |
| `voc_gate` | Table III |
| `method_comparison` | Table VI (arrival time vs. concentration magnitude) |
| `turbulence` | Table IX |

**Paired p-values for the modality comparison.** The fusion vs. TDOA-only p-values come from a paired Wilcoxon signed-rank test on per-scenario mean errors. They are computed from the modality records of the run above:

```bash
python 8-Analysis.py --record ../results/paper/modality/records.parquet \
                     --arm modality --scenario-set laminar \
                     --out ../results/paper/analysis/modality_paired.md
```

Use the "p (per scenario)" column of the first table. At N = 10 and N = 20 it gives 0.0006 and 0.0057, reported in the paper as p < 0.01.

**Figures.** The PNGs written by `13-PaperTables.py` are diagnostic plots, drawn directly from the run's records. The PDF figures in the paper were exported separately from the same saved records, with publication styling, by a plotting script that is not part of this repository. They plot the same statistics as the diagnostic PNGs, but their layout and axes differ; for example, the noise axis of Fig. 9 is linear from 0 to 0.15 ms and logarithmic above that (a symmetric-log axis), while the diagnostic PNG uses a linear axis. Fig. 1 is drawn from `figures/agent_plant_selection.json` and the dataset, and Fig. 2 is a schematic; `13-PaperTables.py` draws neither.

**2. Comparisons and supporting analyses**

```bash
python 7-BenchmarkComparison.py --ns 5 10 20 --out ../results/benchmarks/results_benchmarks.json
python 6-PlacementComparison.py --ns 5 10 20 50 --placements ../figures/placements \
                                --out ../results/placement_comparison/results_placement_comparison.json
python 10-RSSDiagnostic.py      --ns 5 10 20 50 --out-dir ../results/rss_diagnostic
python 11-VarianceDemo.py --h5-extra ../dataset/dataset_turbulent.h5 --ns 5 10 20 \
                          --out-dir ../results/variance_demo
python 9-KhaitValidation.py     # add --wav-dir PATH for the spectral check
```

- `7-BenchmarkComparison.py` covers the adapted prior-art estimators.
- `6-PlacementComparison.py` scores the alternative placement strategies. `figures/placements/` holds the placements used in the paper: QR at five kernel widths, uniform grid, farthest-first, three channel-informed variants and 20 random draws. They were generated with `placement_baselines.py --out-dir ../results/placements`. Column-pivoted QR resolves near-tied pivots differently across platforms and BLAS builds, so regenerated placements can differ slightly; use the shipped files to reproduce the table exactly.
- `11-VarianceDemo.py` covers single-event uncertainty estimation.
- `9-KhaitValidation.py` validates the acoustic model against measurements. Its spectral check needs the public recordings of Khait et al. (2023), Dryad doi:10.5061/dryad.jwstqjqf7.

**Numerical note.** In some scenarios two methods return the same estimate, for example when the VOC gate sets the VOC weight to zero. Their paired difference is then zero up to floating-point rounding (about 10⁻¹⁶ m), and its sign depends on the platform and BLAS build. The Wilcoxon signed-rank test drops exact zeros but not these near-zeros. As a result, the single-event p-values of `11-VarianceDemo.py` (0.088 and 0.313 in the paper) can vary in the second or third decimal across machines, and the fusion win counts of `6-PlacementComparison.py` by one or two scenarios. Mean errors, confidence intervals and every table entry are unaffected.

**Supporting workflow (`run_all.sh`).** `run_all.sh` runs the comparisons above and a set of supporting stages in dependency order, writing each stage into its own subdirectory of `figures/runs/<tag>/`. It does not produce the revised paper's arrival-time results. To run only the comparisons and supporting analyses:

```bash
STAGES="benchmarks comparison rss_diagnostic variance_demo" \
  bash run_all.sh --skip-sim
```

With no `STAGES`, it runs every stage. Its `evaluation`, `onset_sensitivity` and `analysis` stages run and summarize the earlier `3-Analyses.py` sweeps, and their outputs are not the paper's tables. Note that a bare `python 3-Analyses.py` uses concentration-magnitude fitting for Stage 2 (`--voc-method greens`, the default). The arrival-time Stage 2 used in the paper is `--voc-method onset`, which `12-PaperExperiments.py` always uses.

**3. Agent-plant selection (optional)**

```bash
python "2-QR Factorization.py" --out-json ../figures/agent_plant_selection.json
```

**4. Regenerating the dataset (optional, slow)**

```bash
python 1-Simulation.py --out ../dataset/dataset.h5 --csv ../dataset/metadata.csv        # 52 laminar scenarios
WORKERS=4 bash run_sim_sharded.sh                                                        # 12 turbulent scenarios
```

The turbulent batch is sharded across worker processes and merged with `merge_shards.py`. The result does not depend on the number of workers.

## Method summary

**Simulation (`1-Simulation.py`).**
- **Domain:** 15 × 20 × 3 m, with 494 plants on a 0.75 m grid. Each plant is a cylinder 0.05 m in radius and 1.0 m high.
- **Scenarios:** in each one, one plant is the source and the other 493 are candidate receivers.
- **VOC transport:**
  - solved with an explicit finite-volume advection–diffusion solver: first-order upwind advection, centred diffusion, 0.05 m grid, D = 1.6·10⁻⁵ m²/s;
  - the source emits 0.5 nmol m⁻² s⁻¹ from the plant apex;
  - open lateral walls and ceiling; no-flux ground and plant surfaces;
  - sampled at 8 perimeter points and 3 heights (0.75, 1.0 and 1.25 m) per receiver, every second for 120 s.
- **Acoustic propagation:** a direct ray and a ground-reflected ray (image source) with cylinder blockage. SPL(r) = 65 − 20 log₁₀(r/0.1) − 1.6 (r − 0.1) dB, and ToA is the earliest unblocked ray at c = 343 m/s.
- **Scenario set:**
  - 4 sources × (4 wind directions × 3 speeds + calm) = 52 laminar scenarios;
  - 12 turbulent scenarios with Ornstein–Uhlenbeck wind (I = 0.1, 0.25, 0.5; T_L = 10 s) and an eddy diffusivity of 10⁻² m²/s, each matched to a laminar scenario.

**Agent-plant selection (`2-QR Factorization.py`).** A Gaussian sensitivity matrix (σ = 2.0 m, on a 0.375 m source grid) is built over the 490 receivers more than 0.5 m from any source. Agents are ranked by column-pivoted QR and accepted greedily, with a 1.5 m minimum separation.

**Localization (`3-Analyses.py`, with `voc_onset.py` and `voc_forward.py`).**
- **Stage 1:** linearised least-squares TDOA, using 0.5 ms Gaussian ToA jitter per trial. It falls back to the earliest agent when there are fewer than three arrivals. The estimate centres a search box with a 5.5 m half-width.
- **Stage 2:**
  - the along-wind coordinate comes from plume arrival times, using the first threshold crossing of the height-averaged trace, with 5 % relative noise and a threshold of 10 × the noise SD;
  - the cross-wind coordinate is the peak-weighted centroid;
  - the concentration-magnitude Green's-function fit is kept as a control (`--voc-method greens`).
- **Gate and fusion:** a coefficient-of-variation gate (0.5), then inverse-variance fusion with weights computed from the across-trial scatter of each stage.

**Evaluation.**
- Each scenario runs 50 trials with fixed, documented seeds. TDOA-only and fusion share the same acoustic noise draws, so every comparison is paired.
- Confidence intervals are 95 % intervals over per-scenario mean errors. Medians and success rates use the pooled trials.

## Utilities

| File | Purpose |
|---|---|
| `recorder.py` | opt-in per-trial recorder used by `--record` |
| `8-Analysis.py` | paired tests and stratified summaries from recorded tables |
| `check_recorder_regression.py` | checks that recording leaves every result bit-identical |
| `benchmarks.py` | adapted prior-art estimators used by `7-BenchmarkComparison.py` |

## Citation

If you use this code or dataset, please cite the accompanying manuscript.

## License

The code is released under the MIT License (`LICENSE`). The dataset in `dataset/` is released under CC BY 4.0 (`dataset/LICENSE`).
