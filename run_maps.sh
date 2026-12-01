#!/bin/bash
# GRS pivot 2026-09-05: reproduce runs with array dumps for map figures (same config, seed 42).
set -x
P=python
$P src/pipeline.py --mode real --source data/coherence        --ref data/periyar2018_flood_ref_grid.tif --rain data/rain_event1_tail3.csv --outdir outputs_maps_k18
$P src/pipeline.py --mode real --source data/coherence_event2 --ref data/periyar2019_flood_ref.tif      --rain data/rain_event2_tail3.csv --outdir outputs_maps_k19
$P src/pipeline.py --mode real --source data/coherence_sikkim --ref data/sikkim2023_change_ref.tif      --rain data/rain_sikkim_tail3.csv --outdir outputs_maps_sikkim
$P src/pipeline.py --mode real --source data/coherence_hyd    --ref data/hyderabad2020_flood_ref.tif    --rain data/rain_hyd_tail3.csv    --outdir outputs_maps_hyd
$P src/pipeline.py --mode real --source data/coherence_assam  --ref data/assam2020_flood_ref.tif        --rain data/rain_assam_tail3.csv  --outdir outputs_maps_assam
$P src/pipeline.py --mode transfer --source data/coherence --source2 data/coherence_event2 --ref data/periyar2018_flood_ref_grid.tif --ref2 data/periyar2019_flood_ref.tif --rain data/rain_event1_tail3.csv --rain2 data/rain_event2_tail3.csv --ensemble 5 --outdir outputs_maps_transfer_rain
$P src/pipeline.py --mode transfer --source data/coherence --source2 data/coherence_event2 --ref data/periyar2018_flood_ref_grid.tif --ref2 data/periyar2019_flood_ref.tif --ensemble 5 --outdir outputs_maps_transfer_uncond
echo ALL_DONE
