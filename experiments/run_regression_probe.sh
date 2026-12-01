#!/bin/bash
# Regression check of the revised pipeline at default settings (Kerala 2018 within event, Kerala pair
# cross-event, rain-conditioned), with timings. Usage: bash experiments/run_regression_probe.sh
cd "$(dirname "$0")/.." || exit 1
mkdir -p experiments/logs
LOG=experiments/logs/regression_probe.log
echo "start $(date -Iseconds)" > "$LOG"
S=$(date +%s)
python src/pipeline.py --mode real --source data/coherence --ref data/periyar2018_flood_ref_grid.tif \
  --rain data/rain_event1_tail3.csv --outdir outputs_r1_regression_k18 >> "$LOG" 2>&1
echo "within_k18_seconds $(( $(date +%s) - S ))" >> "$LOG"
S=$(date +%s)
python src/pipeline.py --mode transfer --source data/coherence --source2 data/coherence_event2 \
  --ref data/periyar2018_flood_ref_grid.tif --ref2 data/periyar2019_flood_ref.tif \
  --rain data/rain_event1_tail3.csv --rain2 data/rain_event2_tail3.csv --ensemble 5 --outdir outputs_r1_regression_transfer >> "$LOG" 2>&1
echo "transfer_k18k19_cond_seconds $(( $(date +%s) - S ))" >> "$LOG"
echo "done $(date -Iseconds)" >> "$LOG"
