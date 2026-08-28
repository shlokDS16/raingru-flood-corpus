# RUNBOOK — every tool, step by step

Two ways to run this project:

- **Synthetic demo (works right now, no accounts):** proves the code + shows the mechanism.
  ```bash
  cd periyar_ccd_rnn
  pip install -r requirements.txt
  python src/pipeline.py --mode synthetic
  # -> outputs/fig_*.png + metrics.json  (all figures labelled SYNTHETIC)
  ```
- **Real data (for the paper's actual numbers):** follow §1–§8 below.

Everything below is **free**. Nothing requires paid software or a GPU you don't have (Colab gives one).

---

## 1. Accounts to create (all free, ~10 min)

| Account | Why | Link |
|---|---|---|
| **NASA Earthdata** | search Sentinel-1 + order HyP3 coherence | https://urs.earthdata.nasa.gov/users/new |
| **Google** (you likely have one) | Colab GPU + Drive + Earth Engine | colab.research.google.com |
| Copernicus Data Space *(optional)* | alt. SLC source / cloud InSAR | https://dataspace.copernicus.eu |
| Google Earth Engine *(optional)* | Sentinel-2 NDWI ground truth / GRD cross-check | https://earthengine.google.com (sign up) |

After creating the Earthdata login, sign in once at **https://search.asf.alaska.edu** and accept the HyP3 terms.

---

## 2. Confirm the Sentinel-1 scenes on ASF Vertex (do this BEFORE ordering)

Our candidate dates are from the literature and **must be verified** (integrity):

1. Go to https://search.asf.alaska.edu → **Filters**.
2. Dataset = **Sentinel-1**; Beam Mode = **IW**; Processing Level = **SLC**; Flight Direction = **Descending**.
3. Draw the AOI box over the lower Periyar / Ernakulam floodplain (≈10.0–10.22°N, 76.28–76.52°E).
4. Date range 2017-06-01 → 2018-09-30. Search.
5. In results, read the **Path** column (= relative orbit). Keep the track that fully covers your AOI
   (**63** is the documented one; confirm). Note the **Frame** and exact acquisition dates.
6. Record the scene names for: the pre-event pair (~21 Jul & 2 Aug 2018), the **co-event pair (~14 & 26
   Aug 2018)**, the post pair (~26 Aug & 7 Sep 2018), and the full 2017→Aug-2018 series for training.

> If Track 63 doesn't fully cover the AOI, pick the descending track that does and update `config.yaml`.

---

## 3. Order coherence from HyP3

**Option A — the notebook (recommended):** run `notebooks/01_fetch_hyp3_coherence.ipynb`. It searches,
builds consecutive pairs, submits `submit_insar_job(...)` per pair, waits, and downloads.

**Option B — Vertex web UI:** select a scene → **On Demand** → **InSAR GAMMA** → set looks (20×4 ≈ 80 m,
cheaper; 10×2 ≈ 40 m) → submit for each consecutive pair. Download when done.

- Free tier ≈ **8000 credits/month**; full-scene InSAR = **10 credits (80 m) / 15 (40 m)** per pair;
  a full multi-year series is well within quota.
- The file you need from each job is **`*_corr.tif`** (interferometric coherence, 0–1).
- Put them in `data/coherence/` and **rename to `coh_YYYYMMDD_YYYYMMDD_corr.tif`** so alphabetical order
  equals chronological order (the loader sorts by filename).

---

## 4. Prepare the reference flood map (ground truth) — REAL + cited

Pick one (or combine) and clip/rasterize it to the **same grid, extent, CRS** as your coherence rasters,
saved as `data/reference_flood.tif` (pixel value 1 = flooded/affected):

- **NRSC / ISRO Bhuvan-NDEM** Kerala 2018 flood-inundation layer — the authoritative Indian product.
  Portal: https://bhuvan.nrsc.gov.in and https://ndem.nrsc.gov.in .
- **Sentinel-2 NDWI** for ~21 Aug 2018 (Earth Engine): `NDWI = (B3 − B8)/(B3 + B8)`, threshold > 0 → water.
- **Published Sentinel-1 flood extents** (Tiwari et al. 2020 PLoS ONE; Vanama et al. 2021) for comparison.
- Always **mask permanent water** (JRC Global Surface Water, GEE `JRC/GSW1_4/GlobalSurfaceWater`) so
  metrics reflect *new* flooding — the pipeline accepts a water mask.

Aligning grids (example, GDAL): `gdalwarp -t_srs <coh_crs> -te <xmin ymin xmax ymax> -tr <px> <px> -r mode ref_src.tif data/reference_flood.tif`

---

## 5. Run the pipeline on real data (Colab GPU)

1. Open **`notebooks/02_run_pipeline_colab.ipynb`** in Colab; Runtime → **Change runtime type → GPU (T4)**.
2. Upload the `periyar_ccd_rnn/` code (or `git clone` your repo).
3. Put `data/coherence/*_corr.tif` and `data/reference_flood.tif` in place (Drive mount or upload).
4. Run all cells → `outputs/` gets `fig_maps.png`, `fig_zhist.png`, `fig_roc.png`, `fig_metrics.png`,
   `fig_pixel.png`, and `metrics.json` with **F1 / IoU / κ / AUC** for CCD vs plain vs enhanced.
5. For a bigger model closer to the reference (~265k params), set `model.hidden: 256` in `config.yaml`.

---

## 6. Inspect in QGIS (optional but useful)

Free from https://qgis.org . Drag in the `*_corr.tif` rasters and your damage-proxy GeoTIFF to eyeball
alignment with the flood path and OpenStreetMap basemap. Good for spotting mis-registration.

---

## 7. Dam-coupling / attribution data (for the Phase-3 figure)

- **Reservoir level + release:** CWC *Kerala Floods August 2018 Study Report* (Idukki/Mullaperiyar tables)
  — https://sdma.kerala.gov.in ; and Sudheer et al. 2019, *Current Science* 116(5):780–794.
- **Rainfall:** IMD gridded 0.25° (imdpune.gov.in) or GPM IMERG / CHIRPS; NASA POWER daily API for a quick series.
- Plot reservoir release + rainfall vs the coherence-loss/anomaly pulse to show the flood was release-driven.

---

## 8. Archive for reproducibility (do before submission)

- Push the code to **GitHub**; tag a release.
- Archive that release to **Zenodo** (GitHub↔Zenodo integration) → get a DOI.
- **Data Availability Statement** to paste into the paper:
  > *Sentinel-1 SLC products (IW, descending, relative orbit 63; product IDs listed in Supplementary
  > Table S1) are freely available from the Alaska Satellite Facility. Interferometric coherence was
  > produced with ASF HyP3 (INSAR_GAMMA, <looks>). Reference flood data are from NRSC/ISRO Bhuvan-NDEM.
  > All code and derived damage-proxy products are archived at Zenodo (DOI: <…>) and GitHub (<url>).*

---

## 9. Who does what

| Step | You run | I (Claude) provide |
|---|---|---|
| Confirm scenes (Vertex) | ✅ | exact filter settings (§2) |
| Order coherence (HyP3) | ✅ | notebook 01 + credits guidance |
| Ground-truth prep | ✅ | sources + alignment commands (§4) |
| Run pipeline (Colab) | ✅ | notebook 02 + all algorithm code |
| Interpret / write paper | together | figures, metrics, and the full draft (Phase 3) |

---

## 9b. Top-tier (ISPRS) additions — second event + ablation/transfer

Targeting ISPRS J P&RS (IF 12.9) needs a **second flood event** (generalization) and the ablation/UQ runs.

**Second event (recommended: Kerala 2019 flood).** Repeat §2–§4 for the second event: confirm its
Sentinel-1 dates on Vertex, order HyP3 coherence into `data/coherence_event2/`, and prepare
`data/reference_flood_event2.tif`. (A different-region dam-flood gives a stronger *spatial* transfer
claim but is harder — either works; the code is generic.)

**Runs:**
```bash
# Synthetic top-tier demo (ablation + transfer + calibrated UQ), full settings:
python src/pipeline.py --mode ablation --epochs 20 --ensemble 5

# REAL cross-event generalization (train event1 -> test event2 and vice-versa):
python src/pipeline.py --mode transfer \
  --source data/coherence         --ref  data/reference_flood.tif \
  --source2 data/coherence_event2 --ref2 data/reference_flood_event2.tif \
  --ensemble 5
```
- For the paper, set `model.hidden: 256` in `config.yaml`, run the **ensemble (n ≥ 5)**, full epochs, and
  report: the **ablation table** (CCD/plain/enhanced/transformer/ensemble), **bootstrap-CI** metrics,
  **cross-event transfer** (both directions), and **calibration** (reliability + ECE).
- Add **area-adjusted accuracy with 95% CIs** (Olofsson et al. 2014) using a stratified random reference
  sample on the real data (recommended by ISPRS-tier reviewers).

## 9c. What to send me for Phase-3 drafting

When your real runs finish, hand me these and I draft the paper with real numbers (using your
research-paper skill):
- `outputs/metrics.json` for **each** real single-event run (Periyar 2018, Kerala 2019).
- `outputs_transfer/transfer.json` + `transfer_*.png` (cross-event generalization, both directions).
- `outputs_ablation/ablation.json` + `abl_*.png` if you run the ablation on real data.
- The exact **Sentinel-1 product IDs**, relative orbit, dates, and **HyP3 job settings** (looks, water mask)
  — needed for the Data Availability Statement + Supplementary Table.
- Your **reference-map source(s)**, acquisition date, and how you rasterized/aligned them.
- Any deviation from the candidate dates/AOI in `config.yaml`.

## 9d. Phase 1C — rain-conditioned forecasting (C1) + applicability envelope (C2)

New in Phase 1C (2026-08-26), motivated by the two-event diagnostic (2019's co-event
acquisition sat inside the rain peak → scene-wide decorrelation drowned the flood signal):

- **`--rain <file>`** (real mode) / **`--rain` + `--rain2`** (transfer): per-epoch rain series →
  trains a **RainGRU** (same BiGRU+attention architecture + a target-aligned exogenous rain
  channel) alongside the unconditioned models. The metrics table then contains the C1 ablation
  directly (EnhancedGRU vs RainGRU).
- **Rain file format:** CSV with the value in the LAST column (`pair,rain_mm` with a header) or
  a `.npy` array — ONE value per coherence pair, in temporal order. Index t = rain associated
  with pair t. Two conventions are exported by `notebooks/step5_rain_series_cells.py` (CHIRPS
  daily, AOI mean): `*_total` (accumulated over the pair window) and `*_tail3` (last 3 days
  before the second acquisition — the moisture-at-acquisition mechanism; PRIMARY).
- **`--seeds N`** (real mode): retrains the enhanced/rain models across N seeds and reports
  AUC/F1 ranges — required honesty after the 2026-08-26 finding that Otsu-thresholded F1 is
  seed-unstable when the signal sits near z_min (AUC/PR-AUC are the primary metrics).
- **Applicability outputs** (automatic when a reference is given): `fig_envelope.png` (skill vs
  baseline coherence), plus `envelope` + `stratified` blocks in metrics.json (module
  `src/applicability.py`; cross-event applicability maps via `fit_envelope`/`applicability_map`).
- **Synthetic demo of the whole mechanism** (labeled synthetic, never a result):
  ```bash
  python src/pipeline.py --mode rainsynth
  ```
- Tests: `python tests/test_rain.py` (27 checks: covariate windows/alignment, loaders,
  rain-confounded generator, conditioned>unconditioned recovery, envelope, pipeline smoke).

## 10. Troubleshooting

- **HyP3 job fails / no `_corr.tif`:** ensure the pair is InSAR-GAMMA (not RTC); check both scenes share the
  same track/frame.
- **Coherence rasters differ in size:** they must share grid/extent — reprocess with the same AOI or
  `gdalwarp` them to a common grid before stacking.
- **Colab out of memory:** shrink the AOI box in `config.yaml`, or use 80 m looks.
- **Model over-flags everything:** raise `detect.z_min`, or add more pre-event epochs so the baseline is better learned.
