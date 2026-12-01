#!/bin/bash
# Queue p2c (after p2b): E5 (12-day rain totals, --rain-kind total) for Sikkim, Hyderabad and Assam, seeds as
# the corresponding E1 runs.
# Resumable: a job with a DONE marker is skipped. Usage: bash experiments/run_queue_p2c.sh
cd "$(dirname "$0")/.." || exit 1
EXP=experiments
LOG=$EXP/logs/queue_p2c.log
mkdir -p outputs_r1 "$EXP/logs/jobs"

S5W="42,100,101,102,103"
for F in data/rain_sikkim_total.csv data/rain_hyd_total.csv data/rain_assam_total.csv; do
  [ -f "$F" ] || { echo "missing $F; abort $(date -Iseconds)" >> "$LOG"; exit 1; }
done
JOBS=(
"e5_sikkim_total|--mode real --source data/coherence_sikkim --ref data/sikkim2023_change_ref.tif --rain data/rain_sikkim_tail3.csv --rain-kind total --seed-list $S5W"
"e5_hyd_total|--mode real --source data/coherence_hyd --ref data/hyderabad2020_flood_ref.tif --rain data/rain_hyd_tail3.csv --rain-kind total --seed-list $S5W"
"e5_assam_total|--mode real --source data/coherence_assam --ref data/assam2020_flood_ref.tif --rain data/rain_assam_tail3.csv --rain-kind total --seed-list $S5W"
)

echo "queue start $(date -Iseconds) jobs=${#JOBS[@]}" >> "$LOG"
for J in "${JOBS[@]}"; do
  NAME="${J%%|*}"; ARGS="${J#*|}"; OUT=outputs_r1/$NAME
  [ -f "$OUT/DONE" ] && { echo "skip $NAME (DONE)" >> "$LOG"; continue; }
  echo "START $NAME $(date -Iseconds)" >> "$LOG"
  S=$(date +%s)
  python src/pipeline.py $ARGS --outdir "$OUT" > "$EXP/logs/jobs/$NAME.log" 2>&1
  RC=$?
  OK=$RC
  echo "END $NAME rc=$RC seconds=$(( $(date +%s) - S )) $(date -Iseconds)" >> "$LOG"
  [ $OK -eq 0 ] && date -Iseconds > "$OUT/DONE"
done
echo "queue done $(date -Iseconds)" >> "$LOG"
