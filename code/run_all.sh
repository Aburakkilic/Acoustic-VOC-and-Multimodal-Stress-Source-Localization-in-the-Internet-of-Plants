#!/usr/bin/env bash
# Supporting workflow: comparisons, diagnostics and the earlier 3-Analyses.py
# sweeps, in dependency order.
#
# This runner does NOT produce the revised paper's arrival-time results. Those
# come from 12-PaperExperiments.py followed by 13-PaperTables.py (see the
# README). The evaluation, onset_sensitivity and analysis stages below run
# 3-Analyses.py, whose bare default Stage 2 is concentration-magnitude
# fitting (--voc-method greens).
#
#   STAGES="benchmarks comparison rss_diagnostic variance_demo" \
#     bash run_all.sh --skip-sim    # supporting comparisons only
#   bash run_all.sh --skip-sim      # every stage except the simulation
#   bash run_all.sh                 # every stage
#
# Every stage is independently re-runnable. The simulation stage is resumable
# (it skips scenarios already present), so an interrupted run can be restarted
# with the same command.

set -euo pipefail
cd "$(dirname "$0")"

PY="${PY:-python}"
DATASET_DIR="../dataset"

# figures/ (holding agent_plant_selection.json) is a sibling of code/; one
# level higher is also accepted. This mirrors _resolve_figures_dir() in the
# Python scripts so bash and Python agree.
if [[ -f "../figures/agent_plant_selection.json" ]]; then
  FIG_DIR="../figures"
elif [[ -f "../../figures/agent_plant_selection.json" ]]; then
  FIG_DIR="../../figures"
else
  echo "error: cannot find agent_plant_selection.json in ../figures or ../../figures" >&2
  echo "       run '2-QR Factorization.py' first, or pass FIG_DIR=..." >&2
  exit 1
fi
FIG_DIR="${FIG_DIR_OVERRIDE:-$FIG_DIR}"
# Inputs (agent_plant_selection.json) are read from FIG_DIR; every output of
# this run goes to its own RUN_DIR so archived results in FIG_DIR are never
# overwritten. Each evaluation run gets its own subdirectory because the
# Python scripts write fixed filenames (results_modality_ablation.json, ...).
# To re-run a single stage into an
# existing run, pass RUN_DIR=... explicitly.
AGENTS="${AGENTS:-$FIG_DIR/agent_plant_selection.json}"
RUN_TAG="${RUN_TAG:-$(date +%Y%m%d_%H%M%S)}"
RUN_DIR="${RUN_DIR:-$FIG_DIR/runs/$RUN_TAG}"
LOG_DIR="${LOG_DIR:-$RUN_DIR/logs}"
mkdir -p "$LOG_DIR" "$RUN_DIR"
echo "inputs  : $(cd "$FIG_DIR" && pwd)  (agents: $AGENTS)"
echo "run dir : $(cd "$RUN_DIR" && pwd)"
echo "dataset : $(cd "$DATASET_DIR" && pwd)"
echo "logs    : $(cd "$LOG_DIR" && pwd)"

STAGES="${STAGES:-regression simulation placement evaluation onset_sensitivity benchmarks comparison rss_diagnostic variance_demo analysis}"
SKIP_SIM=0
[[ "${1:-}" == "--skip-sim" ]] && SKIP_SIM=1

have() { [[ " $STAGES " == *" $1 "* ]]; }
banner() { echo; echo "==== $1 ===="; date; }

# ---------------------------------------------------------------------------
# 0. Regression check. Proves the per-trial recorder is inert, i.e. that none
#    of the instrumentation altered the pipeline's results.
#    Stop immediately if it fails -- everything downstream is suspect.
# ---------------------------------------------------------------------------
if have regression; then
  banner "0/8  recorder regression check"
  $PY check_recorder_regression.py 2>&1 | tee "$LOG_DIR/0_regression.log"
fi

# ---------------------------------------------------------------------------
# 1. Turbulent dataset (~13 h). Separate output file: dataset.h5 is never
#    opened for writing. Resumable.
# ---------------------------------------------------------------------------
if have simulation && [[ $SKIP_SIM -eq 0 ]]; then
  banner "1/8  turbulent simulation"
  # Sharded across WORKERS processes and merged; the merged file does not
  # depend on WORKERS. Set WORKERS=1 to run serially. The stage
  # prints a measured per-step cost for this host before committing.
  PY="$PY" WORKERS="${WORKERS:-4}" DATASET_DIR="$DATASET_DIR" LOG_DIR="$LOG_DIR" \
    bash run_sim_sharded.sh 2>&1 | tee "$LOG_DIR/1_simulation.log"
fi

EXTRA=""
[[ -f "$DATASET_DIR/dataset_turbulent.h5" ]] && \
  EXTRA="--h5-extra $DATASET_DIR/dataset_turbulent.h5"

# ---------------------------------------------------------------------------
# 2. Placement variants (minutes). Regenerates the placements into the run
#    directory. The placement comparison (stage 5) uses the shipped paper
#    placements in figures/placements unless PLACEMENTS is set, e.g.
#    PLACEMENTS="$RUN_DIR/placements". QR pivoting resolves near-ties
#    differently across platforms, so regenerated placements can differ.
# ---------------------------------------------------------------------------
if have placement; then
  banner "2/8  placement variants"
  $PY placement_baselines.py --out-dir "$RUN_DIR/placements" \
      2>&1 | tee "$LOG_DIR/2_placements.log"
fi

# ---------------------------------------------------------------------------
# 3. 3-Analyses.py evaluation sweep, with per-trial recording. The long one.
#    These are the earlier evaluations, not the revised paper's results.
#    One run per Stage-2 method, each in its own directory, so identical
#    filenames cannot collide. --voc-method applies to every evaluation in
#    the run.
#    The dedicated greens-vs-onset comparison (voc_method) runs once, in its
#    own directory, and the greens-only forward-model sweep (voc_processing)
#    runs only in the greens run. Check each run_manifest.json and the
#    `stage2_estimator` column before using a record.
#
#    ONSET_EVALS selects the onset evaluations. The default is the set
#    used before. Sweeps designed around the concentration-magnitude model
#    (perturbation, voc_threshold_sweep, voc_gate_sweep, radius_sweep) print a
#    redesign warning under onset; see ONSET_REDESIGN_NOTES in 3-Analyses.py.
# ---------------------------------------------------------------------------
ONSET_EVALS="${ONSET_EVALS:-ablation availability per_source}"
if have evaluation; then
  banner "3/8  3-Analyses evaluation (greens)"
  $PY 3-Analyses.py $EXTRA --agents "$AGENTS" --voc-method greens \
      --skip voc_method onset_sensitivity \
      --record "results_per_trial_greens.parquet" --record-id greens \
      --out-dir "$RUN_DIR/eval_greens" 2>&1 | tee "$LOG_DIR/3a_eval_greens.log"

  banner "3/8  3-Analyses evaluation (onset)"
  # shellcheck disable=SC2086
  $PY 3-Analyses.py $EXTRA --agents "$AGENTS" --voc-method onset \
      --only $ONSET_EVALS \
      --record "results_per_trial_onset.parquet" --record-id onset \
      --out-dir "$RUN_DIR/eval_onset" 2>&1 | tee "$LOG_DIR/3b_eval_onset.log"

  banner "3/8  greens vs onset comparison (voc_method)"
  $PY 3-Analyses.py $EXTRA --agents "$AGENTS" --only voc_method \
      --record "results_per_trial_voc_method.parquet" --record-id voc_method \
      --out-dir "$RUN_DIR/voc_method" 2>&1 | tee "$LOG_DIR/3d_voc_method.log"
fi

# ---------------------------------------------------------------------------
# 3c. Onset-stage sensitivity. Own record file so its off-default rows can
#     never be pooled with the canonical arms.
# ---------------------------------------------------------------------------
if have onset_sensitivity; then
  banner "3c/8  onset sensitivity"
  $PY 3-Analyses.py $EXTRA --agents "$AGENTS" --voc-method onset \
      --only onset_sensitivity \
      --record "results_per_trial_onset_sensitivity.parquet" \
      --record-id onset_sensitivity \
      --out-dir "$RUN_DIR/onset_sensitivity" \
      2>&1 | tee "$LOG_DIR/3c_onset_sensitivity.log"
fi

# ---------------------------------------------------------------------------
# 4. Adapted prior-art benchmarks.
# ---------------------------------------------------------------------------
if have benchmarks; then
  banner "4/8  adapted benchmarks"
  mkdir -p "$RUN_DIR/benchmarks"
  $PY 7-BenchmarkComparison.py --ns 5 10 20 --agents "$AGENTS" \
      --out "$RUN_DIR/benchmarks/results_benchmarks.json" \
      --record "per_trial_benchmarks.parquet" \
      2>&1 | tee "$LOG_DIR/4_benchmarks.log"
fi

# ---------------------------------------------------------------------------
# 5. Placement comparison through the pipeline.
# ---------------------------------------------------------------------------
if have comparison; then
  banner "5/8  placement comparison"
  mkdir -p "$RUN_DIR/placement_comparison"
  $PY 6-PlacementComparison.py --ns 5 10 20 50 \
      --placements "${PLACEMENTS:-$FIG_DIR/placements}" \
      --out "$RUN_DIR/placement_comparison/results_placement_comparison.json" \
      --record "per_trial_placement.parquet" \
      2>&1 | tee "$LOG_DIR/5_placement_comparison.log"
fi

# ---------------------------------------------------------------------------
# 5b. RSS baseline diagnostics: range bias, RSS variants versus density
#     (the benchmark table's RSS row), the SPL-noise tolerance and the
#     omitted +log 2.7 term. Minutes; reads the dataset only.
# ---------------------------------------------------------------------------
if have rss_diagnostic; then
  banner "5b/8  RSS diagnostics"
  $PY 10-RSSDiagnostic.py --ns 5 10 20 50 --agents "$AGENTS" \
      --out-dir "$RUN_DIR/rss_diagnostic" \
      2>&1 | tee "$LOG_DIR/5b_rss_diagnostic.log"
fi

# ---------------------------------------------------------------------------
# 5c. Single-event uncertainty demonstration. Minutes.
# ---------------------------------------------------------------------------
if have variance_demo; then
  banner "5c/8  single-event variance demo"
  $PY 11-VarianceDemo.py $EXTRA --ns 5 10 20 --agents "$AGENTS" \
      --out-dir "$RUN_DIR/variance_demo" \
      2>&1 | tee "$LOG_DIR/5c_variance_demo.log"
fi

# ---------------------------------------------------------------------------
# 6. Post-run analysis of this runner's records. Cheap, reads only the
#    recorded tables. The revised paper's tables are written by
#    13-PaperTables.py, not by this stage.
# ---------------------------------------------------------------------------
if have analysis; then
  banner "6/8  post-run analysis"
  AN="$RUN_DIR/analysis"
  mkdir -p "$AN"
  # The pooled report mixes canonical arms with the off-default sweeps; it is
  # only an index of what the run produced. The per-arm summaries below
  # each cover one arm, one sub-arm and one scenario set.
  $PY 8-Analysis.py \
      --record "$RUN_DIR"/*/results_per_trial_*.parquet \
               "$RUN_DIR"/*/per_trial_*.parquet \
      --out "$AN/analysis_report.md" \
      2>&1 | tee "$LOG_DIR/6_analysis.log"

  # Per-arm summaries: one arm, one sub-arm, one scenario set per file.
  for SET in laminar turbulent; do
    for METHOD in greens onset; do
      if [[ -f "$RUN_DIR/eval_$METHOD/results_per_trial_$METHOD.parquet" ]]; then
        $PY 8-Analysis.py \
            --record "$RUN_DIR/eval_$METHOD/results_per_trial_$METHOD.parquet" \
            --arm ablation --scenario-set "$SET" \
            --out "$AN/analysis_ablation_${METHOD}_$SET.md" \
            2>&1 | tee -a "$LOG_DIR/6_analysis.log"
      fi
    done
    for SUB in greens onset; do
      $PY 8-Analysis.py \
          --record "$RUN_DIR/voc_method/results_per_trial_voc_method.parquet" \
          --arm voc_method --sub-arm "$SUB" --scenario-set "$SET" \
          --out "$AN/analysis_${SUB}_$SET.md" \
          2>&1 | tee -a "$LOG_DIR/6_analysis.log"
    done
    # Onset sensitivity at its default configuration, as the control that the
    # sweep cells are read against.
    OS="$RUN_DIR/onset_sensitivity/results_per_trial_onset_sensitivity.parquet"
    if [[ -f "$OS" ]]; then
      $PY 8-Analysis.py --record "$OS" \
          --arm onset_sensitivity --sub-arm "thresh_mult=10.0" \
          --scenario-set "$SET" \
          --out "$AN/analysis_onset_sensitivity_default_$SET.md" \
          2>&1 | tee -a "$LOG_DIR/6_analysis.log"
    fi
  done
fi

banner "done"
echo "Results   : $RUN_DIR"
echo "Logs      : $LOG_DIR"
echo "Report    : $RUN_DIR/analysis/analysis_report.md"
