#!/bin/bash
# Queue p2: E3 (rain-input controls, Kerala pair and Sikkim) and E1 (ten training seeds within event).
# Resumable: a job with a DONE marker is skipped. Usage: bash experiments/run_queue_p2_v2.sh
cd "$(dirname "$0")/.." || exit 1
EXP=experiments
LOG=$EXP/logs/queue_p2.log
mkdir -p outputs_r1 "$EXP/logs/jobs"

K18="--source data/coherence --ref data/periyar2018_flood_ref_grid.tif --rain data/rain_event1_tail3.csv"
K19S="--source2 data/coherence_event2 --ref2 data/periyar2019_flood_ref.tif"
K19R="--rain2 data/rain_event2_tail3.csv"
TR="--mode transfer --source data/coherence --ref data/periyar2018_flood_ref_grid.tif $K19S --ensemble 5"
RAINS="--rain data/rain_event1_tail3.csv $K19R"
SIK="--mode real --source data/coherence_sikkim --ref data/sikkim2023_change_ref.tif --rain data/rain_sikkim_tail3.csv"
E3S="10,20,30,40,50"
SK5="42,100,101,102,103"
E1S="42,100,101,102,103,104,105,106,107,108"
# Sikkim and Assam are split in two jobs; each run trains the default seed 42 first, so the second half repeats
# seed 42 as a determinism check.
E1A="42,100,101,102,103"
E1B="104,105,106,107,108"

JOBS=(
"e3_k1819_real|$TR $RAINS --seed-list $E3S --dump-musigma"
"e3_k1819_uncond|$TR --seed-list $E3S --dump-musigma"
"e3_k1819_constant|$TR $RAINS --seed-list $E3S --rain-control constant"
"e3_k1819_coevmean|$TR $RAINS --seed-list $E3S --rain-control coevent_mean"
"e3_k1819_shuffle_p1|$TR $RAINS --seed-list 10 --rain-control shuffle --rain-perm-seed 1"
"e3_k1819_shuffle_p2|$TR $RAINS --seed-list 20 --rain-control shuffle --rain-perm-seed 2"
"e3_k1819_shuffle_p3|$TR $RAINS --seed-list 30 --rain-control shuffle --rain-perm-seed 3"
"e3_k1819_shuffle_p4|$TR $RAINS --seed-list 40 --rain-control shuffle --rain-perm-seed 4"
"e3_k1819_shuffle_p5|$TR $RAINS --seed-list 50 --rain-control shuffle --rain-perm-seed 5"
"e3_sikkim_constant|$SIK --seed-list $SK5 --rain-control constant"
"e3_sikkim_coevmean|$SIK --seed-list $SK5 --rain-control coevent_mean"
"e3_sikkim_shuffle_p1|$SIK --seed-list 42 --rain-control shuffle --rain-perm-seed 1"
"e3_sikkim_shuffle_p2|$SIK --seed-list 100 --rain-control shuffle --rain-perm-seed 2"
"e3_sikkim_shuffle_p3|$SIK --seed-list 101 --rain-control shuffle --rain-perm-seed 3"
"e3_sikkim_shuffle_p4|$SIK --seed-list 102 --rain-control shuffle --rain-perm-seed 4"
"e3_sikkim_shuffle_p5|$SIK --seed-list 103 --rain-control shuffle --rain-perm-seed 5"
"e1_k19|--mode real --source data/coherence_event2 --ref data/periyar2019_flood_ref.tif --rain data/rain_event2_tail3.csv --seed-list $E1S"
"e1_hyd|--mode real --source data/coherence_hyd --ref data/hyderabad2020_flood_ref.tif --rain data/rain_hyd_tail3.csv --seed-list $E1S"
"e1_k18|--mode real $K18 --seed-list $E1S"
"e1_assam_a|--mode real --source data/coherence_assam --ref data/assam2020_flood_ref.tif --rain data/rain_assam_tail3.csv --seed-list $E1A"
"e1_sikkim_a|$SIK --seed-list $E1A"
"e1_assam_b|--mode real --source data/coherence_assam --ref data/assam2020_flood_ref.tif --rain data/rain_assam_tail3.csv --seed-list $E1B"
"e1_sikkim_b|$SIK --seed-list $E1B"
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
