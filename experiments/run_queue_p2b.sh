#!/bin/bash
# Queue p2b (after p2): E4 (archive truncation: 12 preceding pairs in blocks ending 0, 6 and 12 pairs before the
# detection window, and 19 pairs; full archive = the E1 runs), E3 for Assam 2020 and Kerala 2018 (its real and
# unconditioned runs are also an E2 case), the other E2 cases, and the E5 jobs for the Kerala events.
# Resumable: a job with a DONE marker is skipped. Usage: bash experiments/run_queue_p2b.sh
cd "$(dirname "$0")/.." || exit 1
EXP=experiments
LOG=$EXP/logs/queue_p2b.log
mkdir -p outputs_r1 "$EXP/logs/jobs"

K18S="--source data/coherence --ref data/periyar2018_flood_ref_grid.tif"
K18R="data/rain_event1_tail3.csv"
ASS="--source data/coherence_assam --ref data/assam2020_flood_ref.tif"
ASSR="data/rain_assam_tail3.csv"
SIKR="data/rain_sikkim_tail3.csv"
HYDR="data/rain_hyd_tail3.csv"
S5W="42,100,101,102,103"
S5T="10,20,30,40,50"
# transfer A = Assam, B = Kerala 2018
TAK="--mode transfer $ASS --source2 data/coherence --ref2 data/periyar2018_flood_ref_grid.tif --ensemble 5"
RAK="--rain $ASSR --rain2 $K18R"
# transfer A = Kerala 2018, B = Hyderabad / Sikkim (A_to_B = K18 -> other, as in Table 5)
TKH="--mode transfer $K18S --source2 data/coherence_hyd --ref2 data/hyderabad2020_flood_ref.tif --ensemble 5"
TKS="--mode transfer $K18S --source2 data/coherence_sikkim --ref2 data/sikkim2023_change_ref.tif --ensemble 5"
TKK="--mode transfer $K18S --source2 data/coherence_event2 --ref2 data/periyar2019_flood_ref.tif --ensemble 5"
WK18="--mode real $K18S --rain $K18R"
WASS="--mode real $ASS --rain $ASSR"
WSIK="--mode real --source data/coherence_sikkim --ref data/sikkim2023_change_ref.tif --rain $SIKR"
WK19="--mode real --source data/coherence_event2 --ref data/periyar2019_flood_ref.tif --rain data/rain_event2_tail3.csv"

# co_index = number of pairs - 1 (coherence.load_stack); verified per job from the log below
nco() { echo $(( $(ls "$1"/*_corr.tif | wc -l) - 1 )); }
CK=$(nco data/coherence); CA=$(nco data/coherence_assam); CS=$(nco data/coherence_sikkim)
e4() {  # name prefix, within-event args, co_index
  local P=$1 A=$2 C=$3
  echo "e4_${P}_d12_e0|$A --seed-list $S5W --train-epochs $((C-12)):$C"
  echo "e4_${P}_d12_e6|$A --seed-list $S5W --train-epochs $((C-18)):$((C-6))"
  echo "e4_${P}_d12_e12|$A --seed-list $S5W --train-epochs $((C-24)):$((C-12))"
  echo "e4_${P}_d19_e0|$A --seed-list $S5W --train-epochs $((C-19)):$C"
}
declare -A ECO=([k18]=$CK [assam]=$CA [sikkim]=$CS)

JOBS=()
while IFS= read -r L; do JOBS+=("$L"); done < <(e4 k18 "$WK18" $CK; e4 assam "$WASS" $CA; e4 sikkim "$WSIK" $CS)
JOBS+=(
"e3_assam_k18_real|$TAK $RAK --seed-list $S5T --dump-musigma"
"e3_assam_k18_uncond|$TAK --seed-list $S5T --dump-musigma"
"e3_assam_k18_constant|$TAK $RAK --seed-list $S5T --rain-control constant"
"e3_assam_k18_coevmean|$TAK $RAK --seed-list $S5T --rain-control coevent_mean"
"e3_assam_k18_shuffle_p1|$TAK $RAK --seed-list 10 --rain-control shuffle --rain-perm-seed 1"
"e3_assam_k18_shuffle_p2|$TAK $RAK --seed-list 20 --rain-control shuffle --rain-perm-seed 2"
"e3_assam_k18_shuffle_p3|$TAK $RAK --seed-list 30 --rain-control shuffle --rain-perm-seed 3"
"e3_assam_k18_shuffle_p4|$TAK $RAK --seed-list 40 --rain-control shuffle --rain-perm-seed 4"
"e3_assam_k18_shuffle_p5|$TAK $RAK --seed-list 50 --rain-control shuffle --rain-perm-seed 5"
"e2_k18_hyd_rain|$TKH --rain $K18R --rain2 $HYDR --seed-list $S5T"
"e2_k18_hyd_uncond|$TKH --seed-list $S5T"
"e2_k18_sikkim_rain|$TKS --rain $K18R --rain2 $SIKR --seed-list $S5T"
"e2_k18_sikkim_uncond|$TKS --seed-list $S5T"
"e5_k18_total|$WK18 --rain-kind total --seed-list $S5W"
"e5_k19_total|$WK19 --rain-kind total --seed-list $S5W"
"e5_k1819_total|$TKK --rain $K18R --rain2 data/rain_event2_tail3.csv --rain-kind total --seed-list $S5T"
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
  case "$NAME" in e4_*)
    EV=${NAME#e4_}; EV=${EV%%_*}
    GOT=$(grep -o "co_index=[0-9]*" "$EXP/logs/jobs/$NAME.log" | head -1 | cut -d= -f2)
    if [ "$GOT" != "${ECO[$EV]}" ]; then echo "CO_INDEX MISMATCH $NAME log=$GOT expected=${ECO[$EV]}" >> "$LOG"; OK=9; fi ;;
  esac
  echo "END $NAME rc=$RC seconds=$(( $(date +%s) - S )) $(date -Iseconds)" >> "$LOG"
  [ $OK -eq 0 ] && date -Iseconds > "$OUT/DONE"
done
echo "queue done $(date -Iseconds)" >> "$LOG"
