#!/usr/bin/env bash
# Run the 12-scenario turbulent batch as N parallel shards, then merge.
#
#   bash run_sim_sharded.sh                  # WORKERS=4
#   WORKERS=6 bash run_sim_sharded.sh
#   WORKERS=1 bash run_sim_sharded.sh        # serial, same output
#
# Why this is safe to parallelize:
#
#   step_voc is single-threaded elementwise NumPy -- memory-bandwidth-bound,
#   no BLAS -- so one scenario cannot use more than one core no matter what.
#   Scenarios are fully independent, and in turbulent mode every random stream
#   is derived from the scenario index (the OU wind from SEED+1000*(idx+1), the
#   acoustic phase from [SEED, 2, idx]). So the merged output does not depend on
#   the number of shards. WORKERS=1 and WORKERS=6 produce the same file.
#
#   Laminar mode is deliberately NOT shardable: its acoustic phase noise comes
#   from one RNG advanced across scenarios, so sharding it would not reproduce
#   the published dataset.h5.
#
# Each worker peaks around 1 GB RSS, so budget WORKERS x 1 GB plus headroom.
# Every shard is resumable: rerun the same command and finished scenarios are
# skipped.

set -euo pipefail
cd "$(dirname "$0")"

PY="${PY:-python}"
WORKERS="${WORKERS:-4}"
DATASET_DIR="${DATASET_DIR:-../dataset}"
LOG_DIR="${LOG_DIR:-../logs}"
OUT="$DATASET_DIR/dataset_turbulent.h5"
CSV="$DATASET_DIR/metadata_turbulent.csv"
N_SCENARIOS=12

mkdir -p "$DATASET_DIR" "$LOG_DIR"

# One core each: keep NumPy/OpenBLAS from oversubscribing when several shards
# run at once. step_voc does not benefit from threads anyway.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

echo "==== turbulent simulation, $WORKERS shard(s) ===="
date

# Measured estimate for this host, printed once before committing.
$PY 1-Simulation.py --mode turbulent --estimate-only

pids=()
for ((i = 0; i < WORKERS; i++)); do
  log="$LOG_DIR/1_simulation.shard${i}of${WORKERS}.log"
  echo "[launch] shard $i/$WORKERS -> $log"
  $PY 1-Simulation.py --mode turbulent --resume \
      --shard "$i/$WORKERS" \
      --out "$OUT" \
      --csv "$CSV" \
      --no-measure \
      > "$log" 2>&1 &
  pids+=($!)
done

# Wait on each PID individually so one failing shard is reported by name
# rather than swallowed. set -e would otherwise abort on the first `wait`.
failed=()
for ((i = 0; i < WORKERS; i++)); do
  if wait "${pids[$i]}"; then
    echo "[done]   shard $i/$WORKERS"
  else
    echo "[FAILED] shard $i/$WORKERS -- see $LOG_DIR/1_simulation.shard${i}of${WORKERS}.log"
    failed+=("$i")
  fi
done

if ((${#failed[@]})); then
  echo
  echo "error: ${#failed[@]} shard(s) failed: ${failed[*]}"
  echo "Fix the cause and rerun this script -- completed scenarios are skipped."
  exit 1
fi

echo
echo "==== merging shards ===="
$PY merge_shards.py \
    "${OUT%.h5}".shard*of"$WORKERS".h5 \
    --csv-shards "${CSV%.csv}".shard*of"$WORKERS".csv \
    --csv-out "$CSV" \
    --out "$OUT" --expect "$N_SCENARIOS" \
    2>&1 | tee "$LOG_DIR/1_simulation_merge.log"

date
echo "Dataset: $OUT"
