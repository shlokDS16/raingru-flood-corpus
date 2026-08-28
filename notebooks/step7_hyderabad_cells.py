# Step 7 (Colab CPU) — EVENT 4 = HYDERABAD Oct-2020 (urban flood; Himayat Sagar / Osman Sagar
# gate releases into the Musi). Tests the envelope's high-coherence prediction on a real city.
#
# ── VERIFIED FACTS (ASF param API 2026-08-27) ──
#   * Hyderabad is covered by S1A **Path 165 DESCENDING — the SAME track as Kerala** (nice
#     corpus consistency). NO ascending IW SLC exists over the city in Sep-Nov 2020; no S1B
#     on this track — S1A 12-day only.
#   * Archive has GAPS: the 2019 monsoon (Aug->Oct 2019) is missing + two skipped cycles
#     (2019-12-26, 2020-05-06). Longest clean 12-day run ending at the flood:
#     **2020-05-18 -> 2020-10-21 = 14 scenes -> 13 pairs** (short archive — same constraint
#     class as Kerala-2019; DISCLOSE in the paper; it also gives a matched short-archive
#     comparison with different acquisition timing).
#   * Co-event pair = **2020-10-09 -> 2020-10-21**, bracketing the Oct 13-14 cloudburst
#     (Deep Depression BOB-02; ~33+ deaths, Musi in spate, both reservoirs' gates opened)
#     AND the Oct 17-18 second spell. Acquisition latency: 7 days after the main peak.
#
# ── DESIGN ──
#   AOI: Hyderabad city + Musi corridor + twin reservoirs: lon 78.30-78.70 E, lat 17.25-17.50 N.
#   Grid: EPSG:4326 @ 0.00075 deg -> W=533, H=333. Project 'hyderabad2020', looks 20x4,
#   apply_water_mask=False. 13 pairs ≈ 130-195 HyP3 credits.
#   Reference: EXACT Kerala UN-SPIDER recipe (VH, DESCENDING, dB-domain ratio > 1.25,
#   focal_mean(50), JRC seasonality>=10, slope<5 [Deccan plateau — appropriate again],
#   connectedPixelCount(25)>8). Only dates change. Honest limitation (same as Kerala):
#   the ratio method sees open-water flooding (Musi corridor, tank spreads) better than
#   urban-core street flooding (double-bounce) — disclosed, consistent across events.

# %% Cell 1 — install + Earthdata login
# (same as step6 Cell 1, but folder data/coherence_hyd)

# %% Cell 2 — find the 14 scenes (P165 DESC, 2020-05-18..10-21), build 13 pairs
# asserts: len(scenes)==14; co-event 20201009 -> 20201021

# %% Cell 3 — submit 13 InSAR jobs, project 'hyderabad2020'

# %% Cell 4 — watch + collect succeeded

# %% Cell 5 — download + crop to grid 533x333 (lon 78.30-78.70, lat 17.25-17.50)

# %% Cell 6 — sanity (13 rasters; last = coh_20201009_20201021; expect urban bright patches)

# %% Cell 7 — CHIRPS rain series -> rain_hyd_total.csv + rain_hyd_tail3.csv
# (co-event tail3 covers Oct 18-21 — right after the Oct 17-18 second spell; the value is
#  itself a WHEN-axis data point)

# %% Cell 8 — GEE Code Editor: Kerala recipe, dates:
#   before = s1('2020-09-20','2020-10-09')   // pre-flood
#   after  = s1('2020-10-13','2020-10-22')   // flood + residual (includes the 10-21 pass)
#   export 'hyderabad2020_flood_S1' -> Drive/periyar

# %% Cell 9 — regrid to 533x333 -> hyderabad2020_flood_ref.tif (mode resampling)

# ── LOCAL RUNS (Claude, RTX 5070 Ti) ──
#   within-event:  --mode real --source data/coherence_hyd --ref data/hyderabad2020_flood_ref.tif
#                  --rain data/rain_hyd_tail3.csv --seeds 3 --outdir outputs_hyd_rain
#   transfer:      Kerala-2018 <-> Hyderabad, rain-conditioned + unconditioned paired
#                  (--outdir outputs_transfer_hyd / outputs_transfer_hyd_uncond)
#
# The runnable cell bodies are provided in chat (this file is the design record; the
# chat versions are identical in content and uncommented for pasting).
