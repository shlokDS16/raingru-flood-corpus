#!/bin/bash
# Queue p2d (after p2c): D27 (training and validation loss per epoch, five within-event runs) and D17
# (unidirectional GRU in the eight cross-event cases). Both were added at the revision stage and were not
# preregistered.
# Resumable: a job with a DONE marker is skipped. Usage: bash experiments/run_queue_p2d.sh
cd "$(dirname "$0")/.." || exit 1
EXP=experiments
LOG=$EXP/logs/queue_p2d.log
mkdir -p outputs_r1 "$EXP/logs/jobs"

S5W="42,100,101,102,103"
S5T="10,20,30,40,50"
K18S="--source data/coherence --ref data/periyar2018_flood_ref_grid.tif"
TKK="--mode transfer $K18S --source2 data/coherence_event2 --ref2 data/periyar2019_flood_ref.tif --ensemble 5"
TKH="--mode transfer $K18S --source2 data/coherence_hyd --ref2 data/hyderabad2020_flood_ref.tif --ensemble 5"
TKS="--mode transfer $K18S --source2 data/coherence_sikkim --ref2 data/sikkim2023_change_ref.tif --ensemble 5"
TAK="--mode transfer --source data/coherence_assam --ref data/assam2020_flood_ref.tif --source2 data/coherence --ref2 data/periyar2018_flood_ref_grid.tif --ensemble 5"
# job: name|variant options|pipeline arguments
JOBS=(
"d27_k19|HIST|--mode real --source data/coherence_event2 --ref data/periyar2019_flood_ref.tif --rain data/rain_event2_tail3.csv --seed-list $S5W"
"d27_hyd|HIST|--mode real --source data/coherence_hyd --ref data/hyderabad2020_flood_ref.tif --rain data/rain_hyd_tail3.csv --seed-list $S5W"
"d27_k18|HIST|--mode real $K18S --rain data/rain_event1_tail3.csv --seed-list $S5W"
"d27_assam|HIST|--mode real --source data/coherence_assam --ref data/assam2020_flood_ref.tif --rain data/rain_assam_tail3.csv --seed-list $S5W"
"d27_sikkim|HIST|--mode real --source data/coherence_sikkim --ref data/sikkim2023_change_ref.tif --rain data/rain_sikkim_tail3.csv --seed-list $S5W"
"d17_k18_k19_gru|PLAIN|$TKK --seed-list $S5T"
"d17_k18_hyd_gru|PLAIN|$TKH --seed-list $S5T"
"d17_k18_sikkim_gru|PLAIN|$TKS --seed-list $S5T"
"d17_assam_k18_gru|PLAIN|$TAK --seed-list $S5T"
)

echo "queue start $(date -Iseconds) jobs=${#JOBS[@]}" >> "$LOG"
for J in "${JOBS[@]}"; do
  NAME="${J%%|*}"; REST="${J#*|}"; VAR="${REST%%|*}"; ARGS="${REST#*|}"; OUT=outputs_r1/$NAME
  case "$VAR" in HIST) OPT="--history $OUT/history.jsonl" ;; PLAIN) OPT="--force-plain" ;; *) echo "bad variant $VAR" >> "$LOG"; continue ;; esac
  [ -f "$OUT/DONE" ] && { echo "skip $NAME (DONE)" >> "$LOG"; continue; }
  echo "START $NAME $(date -Iseconds)" >> "$LOG"
  S=$(date +%s)
  [ "$VAR" = HIST ] && rm -f "$OUT/history.jsonl"
  python "$EXP/run_variant.py" $OPT -- $ARGS --outdir "$OUT" > "$EXP/logs/jobs/$NAME.log" 2>&1
  RC=$?
  OK=$RC
  echo "END $NAME rc=$RC seconds=$(( $(date +%s) - S )) $(date -Iseconds)" >> "$LOG"
  [ $OK -eq 0 ] && date -Iseconds > "$OUT/DONE"
done
echo "queue done $(date -Iseconds)" >> "$LOG"
