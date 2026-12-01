# raingru-flood-corpus, version 1.1.0

Code, configurations, derived data and results for a study of Sentinel-1 coherence forecasting for flood damage-proxy
mapping in five Indian events: Kerala 2018, Kerala 2019, Hyderabad 2020, Assam 2020 and Sikkim 2023.

Concept DOI (all versions, resolves to the latest): https://doi.org/10.5281/zenodo.22142548

Version 1.1.0 retains the contents of version 1.0.0 and adds the experiments of the revised study. Where the revised
results or conclusions differ from those that accompanied version 1.0.0, the revised article takes precedence.

## 1. Files in this record

| File | Content |
|---|---|
| `raingru-flood-corpus-v1.1.0-code.zip` | pipeline, tests, notebooks, job and analysis scripts, JSON results (top folder `raingru-flood-corpus/`) |
| `raingru-flood-corpus-v1.1.0-data.zip` | coherence stacks, reference rasters, rainfall series, evaluation domain, independent layers |
| `README_v1.1.md` | this file (also inside both archives) |

## 2. What is new since version 1.0.0

- `src/pipeline.py`: new options, all inactive by default (`--seed-list`, `--rain-control`, `--rain-perm-seed`,
  `--train-epochs`, `--rain-kind`, `--dump-musigma`), and a dump of the score maps to `arrays*.npz`.
  The other source files are unchanged from version 1.0.0.
- `src/pipeline_pre_r1.py`: the pipeline as it stood before the revision options, used by the regression tests.
- `tests/test_r1_contract.py`: tests of the new options.
- `experiments/`: job queues, analysis scripts and their JSON results (`experiments/logs/`).
- `revision_analyses/`: five CPU analyses added at the revision stage (Supplementary Sections S19 and S20), each with
  its JSON result. They were not preregistered.
- `outputs_r1/`, `outputs_r1_regression_*/`, `outputs_maps_*/`: small per-run outputs (JSON, JSON Lines, CSV).
- `figures_r1/make_fig_r1.py`: figure script of the revised article.
- `gee/`: Google Earth Engine scripts for the added exports and for the Sikkim surface-change reference.
- `run_maps.sh`: seed-42 runs that write the score maps.
- New data: 12-day rainfall totals for Assam, Hyderabad and Sikkim, the CHIRPS export they were taken from, the
  Sikkim evaluation domain and three independent Sentinel-2 layers.

## 3. Placing the data

Unpack the code archive, then copy the folders of the data archive into the code tree as follows.

| In the data archive | Destination in `raingru-flood-corpus/` | Files |
|---|---|---|
| `coherence_kerala2018/` | `data/coherence/` | 37 |
| `coherence_kerala2019/` | `data/coherence_event2/` | 13 |
| `coherence_sikkim2023/` | `data/coherence_sikkim/` | 54 |
| `coherence_hyderabad2020/` | `data/coherence_hyd/` | 13 |
| `coherence_assam2020/` | `data/coherence_assam/` | 27 |
| `references/*.tif` | `data/` | 7 |
| `rain/*.csv` | `data/` (also supplied in the code archive) | 11 |
| `independent/*.tif` | `data/independent/` | 3 |

## 4. Environment

Python with the packages in `requirements.txt`, plus `rasterio` (real data) and `pytest` (contract tests).
`figures_r1/make_fig_r1.py` also needs `geopandas`, `contextily`, `pyproj` and `shapely`.

Versions recorded on 1 December 2026 on the machine used for the revision runs: Python 3.14.3; torch 2.11.0
(CUDA 13.0 build); numpy 2.4.2; scipy 1.17.1; scikit-learn 1.8.0; scikit-image 0.26.0; matplotlib 3.10.8;
PyYAML 6.0.3; rasterio 1.5.1; pytest 9.0.2; geopandas 1.1.4; contextily 1.7.1; pyproj 3.7.2; shapely 2.1.2.
GPU: NVIDIA GeForce RTX 5070 Ti Laptop.

```
python tests/test_core.py
python tests/test_upgrade.py
python tests/test_rain.py
python -m pytest tests/test_r1_contract.py -q
```

On a CPU (set `CUDA_VISIBLE_DEVICES=-1`) the core and upgrade suites passed and the 27 contract tests passed. One check
in `tests/test_rain.py` asks the rain-conditioned model to exceed the unconditioned model by more than 0.05 AUC. The
unconditioned value varied between CPU runs (0.854 to 0.871 over five runs of the version 1.0.0 and 1.1.0 code,
against 0.921 for the conditioned model), so this check lies at its threshold and failed in one of the five runs.

## 5. Map from experiments to scripts and results

Run all commands from `raingru-flood-corpus/`. Job names are folders under `outputs_r1/`. Queues are started with
`bash experiments/<queue>.sh`, in the order p2_v2, p2b, p2c, p2d. A job with a `DONE` marker is skipped.

| ID | Question | Jobs | Queue | Analysis | Result file in `experiments/logs/` |
|---|---|---|---|---|---|
| E1 | Within-event skill over ten training seeds (42, 100 to 108) | `e1_k18`, `e1_k19`, `e1_hyd`, `e1_assam_a`, `e1_assam_b`, `e1_sikkim_a`, `e1_sikkim_b` | `run_queue_p2_v2.sh` | `analyse_e1.py` | `e1_analysis.json` |
| E2 | Cross-event validation, eight cases, ensemble base seeds 10 to 50 | `e3_k1819_real`, `e3_k1819_uncond`; `e3_assam_k18_real`, `e3_assam_k18_uncond`; `e2_k18_hyd_rain`, `e2_k18_hyd_uncond`, `e2_k18_sikkim_rain`, `e2_k18_sikkim_uncond` | p2_v2, p2b | `analyse_p2b.py e2` | `e2_analysis.json` |
| E3 (Kerala pair) | Controls on the rainfall input: constant, co-event value replaced, shuffled | `e3_k1819_*` | p2_v2 | `analyse_e3.py` | `e3_k1819_analysis.json` |
| E3 (Sikkim) | The same controls within Sikkim 2023 | `e3_sikkim_*`, with `e1_sikkim_a` | p2_v2 | `analyse_e3_sikkim.py` | `e3_sikkim_analysis.json` |
| E3 (Assam and Kerala 2018) | The same controls for this cross-event pair | `e3_assam_k18_*` | p2b | `analyse_p2b.py e3c` | `e3c_analysis.json` |
| E4 | Truncation of the pre-event archive to 12 and 19 preceding pairs (Kerala 2018, Assam, Sikkim), with evaluation inside the Sikkim domain | `e4_*`, with the E1 full-archive runs | p2b | `analyse_p2b.py e4` | `e4_analysis.json` |
| E5 | Rainfall total of each 12-day pair in place of the three-day antecedent value | `e5_k18_total`, `e5_k19_total`, `e5_k1819_total` (p2b); `e5_sikkim_total`, `e5_hyd_total`, `e5_assam_total` (p2c) | p2b, p2c | `analyse_p2b.py e5` | `e5_analysis.json` |
| E6 | Agreement of the reference maps and seed-42 score maps with independent Sentinel-2 layers (Kerala 2018, Kerala 2019, Sikkim) | `outputs_maps_k18`, `outputs_maps_k19`, `outputs_maps_sikkim` | `run_maps.sh` | `analyse_e6_independent.py` | `e6_independent.json` |
| D17 | Unidirectional GRU in the eight cross-event cases | `d17_k18_k19_gru`, `d17_k18_hyd_gru`, `d17_k18_sikkim_gru`, `d17_assam_k18_gru` | `run_queue_p2d.sh` with `run_variant.py --force-plain` | `analyse_p2d.py` | `d17_analysis.json` |
| D27 | Training and validation loss at every epoch, five within-event runs | `d27_k18`, `d27_k19`, `d27_hyd`, `d27_assam`, `d27_sikkim` | `run_queue_p2d.sh` with `run_variant.py --history` | `analyse_p2d.py` | `d27_analysis.json` and `outputs_r1/d27_*/history.jsonl` |
| Chance test, seed 42 | Spatial block bootstrap of the seed-42 score maps | `outputs_maps_*` | `run_maps.sh` | `stats_block_bootstrap.py` | `stats_block_bootstrap_seed42.json` |
| Regression check | Revised pipeline at default settings against the first runs | `outputs_r1_regression_k18`, `outputs_r1_regression_transfer` | `run_regression_probe.sh` | none | JSON in the two output folders |

D17 and D27 were added at the revision stage and were not preregistered. In D27 the validation set is a random 20 per
cent of the training windows; it is not a temporal or spatial hold-out.

Analysis commands:

```
python experiments/analyse_e1.py . experiments/logs/e1_analysis.json
python experiments/analyse_e3.py
python experiments/analyse_e3_sikkim.py
python experiments/analyse_p2b.py all
python experiments/analyse_p2d.py
python experiments/analyse_e6_independent.py . data/independent experiments/logs/e6_independent.json
python experiments/stats_block_bootstrap.py . experiments/logs/stats_block_bootstrap_seed42.json
```

These commands overwrite the supplied JSON files; keep a copy for comparison. Script headers refer to a written
experiment plan (`04_EXPERIMENT_PLAN_P2.md`); the plan file is not part of this archive, and the protocol is described
in the article and its Supplementary Material.

### Analyses of Supplementary Sections S19 and S20

These analyses were added at the revision stage and were not preregistered. They train nothing: each recomputes AUC
values from saved score maps. Scripts and results are in `revision_analyses/`.

| Supplement | Question | Arrays read | Script | Result file |
|---|---|---|---|---|
| S19, Table S23 | AUC by pre-event coherence stratum over the ten E1 seeds; high minus low stratum (strata of the main-text stratified table) | `outputs_r1/e1_*`; `outputs_maps_*` (also their `metrics.json`) | `strata_seeds.py` | `strata_seeds.json` |
| S19, Table S24 | Envelope transfer: cross-event AUC in eight coherence bins of the recipient, base seeds 10 to 50 | the E2 runs (`e3_k1819_real`, `e3_k1819_uncond`, `e3_assam_k18_real`, `e3_assam_k18_uncond`, `e2_*`) | `envelope_seeds.py` (uses `src/applicability.py`) | `envelope_seeds.json` |
| S20, Table S25 | Static score (minus pre-event mean coherence) against CCD, with the seed-42 forecasters for comparison | `outputs_maps_{k18,k19,sikkim,hyd,assam}` | `baseline_lowcoh.py` | `baseline_lowcoh.json` |
| S20, Table S25 | Static score against the ten-seed forecasters and the cross-event ensembles | `outputs_r1/e1_*`; the E2 runs | `baseline_seedmeans.py` | `baseline_seedmeans.json` |
| S20, Table S25 | Static score against the plain GRU ensembles of D17; pre-event coherence of the Sikkim reference | `outputs_r1/d17_*`; `outputs_maps_sikkim` | `baseline_gru_cross.py` | `baseline_gru_cross.json` |

Commands (the arrays come from the queues p2_v2, p2b and p2d and from `run_maps.sh`):

```
python revision_analyses/strata_seeds.py . revision_analyses/strata_seeds.json
python revision_analyses/envelope_seeds.py . revision_analyses/envelope_seeds.json
python revision_analyses/baseline_lowcoh.py
python revision_analyses/baseline_seedmeans.py . revision_analyses/baseline_seedmeans.json
python revision_analyses/baseline_gru_cross.py . revision_analyses/baseline_gru_cross.json
```

These commands also overwrite the supplied JSON files. `baseline_seedmeans.py` and `baseline_gru_cross.py`, like
`strata_seeds.py`, import the weighted AUC from `experiments/stats_block_bootstrap.py`.

## 6. What can be reproduced directly, and what needs new runs

The per-run raster arrays (`arrays*.npz`, `musigma*.npz`, about 1.6 GB) are not included. Version 1.0.0
published no such arrays.

- Runs directly on the supplied files: `analyse_p2d.py` and `analyse_e3_sikkim.py` (both reproduced the supplied JSON
  values from a fresh unpacking of this release).
- Needs the arrays, regenerated with the queues or `run_maps.sh` on a GPU: `analyse_e1.py`, `analyse_e3.py`,
  `analyse_p2b.py`, `analyse_e6_independent.py`, `stats_block_bootstrap.py`, and the figure functions that draw score
  maps (`fig6`, `fig8`, `fig13`).
- Also needs the arrays: all five scripts in `revision_analyses/`. Run from a fresh unpacking of this release into
  which the authors' arrays had been copied, they reproduced every value of the supplied JSON files.

Figure script: `python figures_r1/make_fig_r1.py <names>`. Functions `fig1`, `fig2`, `fig8` and `fig13` fetch Esri
basemap tiles at run time. `fig2` and `fig8` also read HydroRIVERS, and `fig1` reads Natural Earth files; these are to
be downloaded from their providers into `figures_r1/_geo/` (the expected paths are given in `fig1` and in the
`hydrorivers` function). The script uses the Arial font.

Rebuilding the Sikkim evaluation domain: `data/r1_sikkim_domain_80m.tif` was exported at 80 m over the area of
interest with the band definitions of `gee/gee_r1_domain_mask.js`, and regridded to the 0.00075 degree reference grid
with mode resampling and source no-data 0, the rule of Cell 9 in `notebooks/step6_sikkim_cells.py`. Band 1 of
`data/sikkim2023_domain.tif` is the domain.

## 7. Notes on determinism

- In the published code the training routine seeded torch after the model had been built. Seed 42 (within event) and
  base seed 10 (cross-event) therefore reproduce the earlier runs; for every other seed, torch is seeded before the
  model is built.
- When the within-event runs of E1 were repeated for D27, the AUC of every model and seed was identical, except for
  the unidirectional GRU at seed 42 (the first model trained in a run, whose initial weights depend on the global
  random state), which differed by 0.0002 to 0.0057.
- Results on other hardware or library versions may differ slightly.

## 8. Not included

- Per-run raster arrays (size above) and per-run PNG figures of the revision runs (about 46 MB); both are
  regenerated by the supplied scripts.
- Run and console logs, provisional analysis files, superseded or duplicate queue scripts, a progress monitor and an
  exploratory check script: they contain machine-specific details or are not behind any reported result.
- The manuscript, its supplement and figures, correspondence and internal working notes. Article figures also contain
  third-party Esri basemap imagery, which this archive does not redistribute.
- The scripts that assemble the article and supplement documents. They hold manuscript text, and the supplement builder
  also holds the plotting code of Supplementary Figures S1 and S2, whose inputs are included.
- HydroRIVERS and Natural Earth downloads (third-party data, available from their providers).
- Earlier versions of the Sikkim domain raster that were not used for evaluation.

Changes made to files for release: machine-specific absolute paths were replaced by paths relative to the repository
root; GPU-sharing and waiting logic was removed from the queue scripts (job names and arguments are unchanged); a
private repository identifier and internal reference codes were removed from comments. In `revision_analyses/`, usage
lines and comments were rewritten for this layout, and the `note` field of each JSON file (a copy of the script header)
was updated to match; no value differs.

## 9. Licence and data sources

Released under the Creative Commons Attribution 4.0 International licence (CC BY 4.0), the licence set on the Zenodo
record. See `LICENCE.txt`.

- Sentinel-1: Copernicus Sentinel data, obtained through the Alaska Satellite Facility; coherence processed with ASF
  HyP3 (Hogenson et al., 2020). Contains modified Copernicus Sentinel data (2017 to 2023).
- Sentinel-2 and the Sentinel-2 cloud probability layer, accessed through Google Earth Engine, for the independent
  layers. Contains modified Copernicus Sentinel data (2018, 2019, 2023).
- Precipitation: CHIRPS daily (Funk et al., 2015).
- Permanent water: JRC Global Surface Water (Pekel et al., 2016). Terrain: SRTM (NASA and USGS).

The source datasets remain subject to the terms of their providers.
