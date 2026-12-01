# RainGRU flood corpus

Code, configurations, and derived products for a study of when and where InSAR coherence time-series flood
damage-proxy mapping works, on five Indian disasters (Kerala 2018, Kerala 2019, Sikkim 2023, Hyderabad 2020,
Assam 2020) under one Sentinel-1 pipeline, with a rain-conditioned forecaster (RainGRU).

Version 1.1.0 adds the experiments of the revised study. Start with `README_v1.1.md`, which maps each
experiment to its scripts and results and states what has changed. The sections below describe the pipeline
as first released.

## Repository layout

```
src/            pipeline code
  coherence.py    stack loading, logit transform, windowing (incl. target-aligned rain channel)
  model.py        GRU, BiGRU-A (bidirectional + attention), transformer comparator
  train.py        Gaussian-NLL training, determinism settings
  ensemble.py     deep-ensemble predictive mean/variance
  detect.py       damage z-scores, Otsu thresholding
  applicability.py  baseline stats, stratified AUC, envelope fitting, applicability maps
  validate.py     metrics (AUC, PR-AUC, F1, kappa), bootstrap, calibration
  figures.py      figure generation
  pipeline.py     entry point: --mode real | transfer | synthetic | rainsynth | ablation
notebooks/      data-acquisition walkthroughs (ASF HyP3 ordering, cropping, CHIRPS export,
                GEE reference scripts) for every event
tests/          runnable suites: core, upgrade, rain, and the contract tests of version 1.1.0
data/           per-event rain series (CSV). Coherence and reference rasters are archived
                on Zenodo (see below) and regenerable with the notebooks.
outputs_*/      metrics.json / transfer.json behind every table and figure of the paper
config.yaml     shared model and training configuration
RUNBOOK.md      step-by-step tool guide
```

## Reproducing the results

Requirements: Python 3.11+ with `torch` (CUDA build recommended), `numpy`, `scikit-learn`,
`scikit-image`, `rasterio`, `pyyaml`, `matplotlib`.

```
# verify the installation (no data needed; labeled-synthetic mechanism tests)
python tests/test_core.py
python tests/test_upgrade.py
python tests/test_rain.py

# within-event run for one event (paths relative to repo root)
python src/pipeline.py --mode real --source data/coherence_assam \
  --ref data/assam2020_flood_ref.tif --rain data/rain_assam_tail3.csv \
  --seeds 3 --outdir outputs_assam_rain

# paired cross-event transfer (conditioned; omit --rain/--rain2 for the unconditioned twin)
python src/pipeline.py --mode transfer \
  --source data/coherence --ref data/periyar2018_flood_ref_grid.tif \
  --source2 data/coherence_assam --ref2 data/assam2020_flood_ref.tif \
  --rain data/rain_event1_tail3.csv --rain2 data/rain_assam_tail3.csv \
  --outdir outputs_transfer_assam --ensemble 5 --epochs 20
```

Coherence stacks and reference rasters for all five events (about 120 MB) are in the
Zenodo deposit; place them under `data/` as shown in `README_v1.1.md`. They can
also be regenerated from scratch with the notebooks: Sentinel-1 scenes are free from the
Alaska Satellite Facility, coherence is produced by ASF HyP3 (projects periyar2018,
periyar2019, sikkim2023, hyderabad2020, assam2020; INSAR_GAMMA, 20x4 looks), rain comes
from CHIRPS via Google Earth Engine, and the reference scripts are included verbatim.

## Data sources

- Sentinel-1 SLC: ESA Copernicus, via the Alaska Satellite Facility
- Coherence processing: ASF HyP3 (Hogenson et al., 2020)
- Precipitation: CHIRPS daily (Funk et al., 2015)
- Permanent water: JRC Global Surface Water; terrain: SRTM

## Archive

- Code and data: Zenodo, https://doi.org/10.5281/zenodo.22142548 (resolves to the latest version)
- Code repository: https://github.com/shlokDS16/raingru-flood-corpus

## Citation

Citation details will be added when the paper is published. Until then, cite this
repository and its Zenodo DOI.
