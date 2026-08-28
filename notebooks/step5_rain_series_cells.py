# Step 5 (Colab) — Phase 1C: export per-epoch RAIN series for Kerala 2018 + 2019 and run
# the rain-conditioned (C1) ablation. Paste each "# %% Cell" block into a Colab cell.
#
# BEFORE RUNNING: re-sync the UPDATED periyar_ccd_rnn folder from the local machine to
# Drive/periyar/ (Phase-1C changed: coherence.py, model.py, synth.py, detect.py, train.py,
# figures.py, pipeline.py; NEW: applicability.py, tests/test_rain.py). Replace the whole
# folder — do not merge by hand.
#
# Verified 2026-08-26 against the GEE catalog:
#   UCSB-CHG/CHIRPS/DAILY   — daily precipitation, band 'precipitation' (mm/day)  [PRIMARY]
#   NASA/GPM_L3/IMERG_V07   — half-hourly, band 'precipitation' (mm/hr)          [alternative]
#
# CONVENTION (must match the coherence stack): epoch t = coherence pair (dateA -> dateB).
#   rain_total = precip accumulated over [dateA, dateB)   (surface-change forcing)
#   rain_tail3 = precip accumulated over [dateB-3d, dateB) (moisture at acquisition —
#                the mechanism that killed 2019: acquisition INSIDE the rain peak)
# Two CSVs per event are written; *_tail3 is the PRIMARY covariate for --rain.

# %% Cell 1 — Earth Engine auth (project periyar-ee)
# import ee
# ee.Authenticate()
# ee.Initialize(project='periyar-ee')
# print('EE OK')

# %% Cell 2 — mount Drive, read pair dates from the coherence filenames
# from google.colab import drive
# drive.mount('/content/drive')
# import os, glob, re
# WORK = '/content/drive/MyDrive/periyar'
# def pairs_from(dirpath):
#     fs = sorted(glob.glob(dirpath + '/coh_*_corr.tif'))
#     out = []
#     for f in fs:
#         a, b = re.findall(r'(\d{8})', os.path.basename(f))[:2]
#         fmt = lambda d: f'{d[:4]}-{d[4:6]}-{d[6:8]}'
#         out.append((fmt(a), fmt(b)))
#     return out
# pairs1 = pairs_from(WORK + '/data/coherence')          # Event 1: 37 pairs
# pairs2 = pairs_from(WORK + '/data/coherence_event2')   # Event 2: 13 pairs
# print(len(pairs1), 'event-1 pairs; co-event', pairs1[-1])
# print(len(pairs2), 'event-2 pairs; co-event', pairs2[-1])
# assert pairs1[-1] == ('2018-08-09', '2018-08-21') and pairs2[-1] == ('2019-07-29', '2019-08-10')

# %% Cell 3 — accumulate CHIRPS rain per pair window (AOI mean), write 2 CSVs per event
# import ee, datetime
# aoi = ee.Geometry.Rectangle([76.28, 10.00, 76.52, 10.22])
# chirps = ee.ImageCollection('UCSB-CHG/CHIRPS/DAILY').select('precipitation')
# def aoi_sum_mm(d0, d1):
#     img = chirps.filterDate(d0, d1).sum()
#     v = img.reduceRegion(ee.Reducer.mean(), aoi, 5566).get('precipitation')
#     v = v.getInfo()
#     return 0.0 if v is None else float(v)
# def tail3(dB):
#     d = datetime.date.fromisoformat(dB)
#     return (d - datetime.timedelta(days=3)).isoformat(), dB
# for tag, pairs in [('event1', pairs1), ('event2', pairs2)]:
#     rows = []
#     for i, (a, b) in enumerate(pairs):
#         tot = aoi_sum_mm(a, b)
#         t0, t1 = tail3(b)
#         tl = aoi_sum_mm(t0, t1)
#         rows.append((f'{a}_{b}', tot, tl))
#         print(f'{tag} {i+1:2d}/{len(pairs)}  {a}->{b}  total={tot:7.1f} mm  tail3={tl:6.1f} mm')
#     with open(f'{WORK}/rain_{tag}_total.csv', 'w') as f:
#         f.write('pair,rain_mm\n')
#         for p, tot, tl in rows: f.write(f'{p},{tot:.2f}\n')
#     with open(f'{WORK}/rain_{tag}_tail3.csv', 'w') as f:
#         f.write('pair,rain_mm\n')
#         for p, tot, tl in rows: f.write(f'{p},{tl:.2f}\n')
#     print('wrote', f'rain_{tag}_total.csv', '+', f'rain_{tag}_tail3.csv')
# # EXPECTED PATTERN (the WHEN mechanism): both co-event windows have LARGE totals, but
# # tail3 should be LARGE for 2019 (acq 08-10 inside the Aug 8-11 peak) and SMALLER for
# # 2018 (acq 08-21, days after the Aug 15-17 peak). Paste the printed lines back to Claude.

# %% Cell 4 — refresh code on /content (must contain the Phase-1C repo!)
# import shutil, os
# DST = '/content/periyar_ccd_rnn'
# if os.path.isdir(DST): shutil.rmtree(DST)
# shutil.copytree(WORK + '/periyar_ccd_rnn', DST)
# ok = os.path.exists(DST + '/src/applicability.py')
# print('Phase-1C code present:', ok)
# assert ok, 'Drive copy is STALE — re-upload the updated periyar_ccd_rnn folder first'

# %% Cell 5 — C1 ablation, Event 1 (rain-conditioned vs unconditioned; seed ranges; envelope)
# %cd /content/periyar_ccd_rnn
# !python src/pipeline.py --mode real \
#   --source {WORK}/data/coherence --ref {WORK}/periyar2018_flood_ref_grid.tif \
#   --rain {WORK}/rain_event1_tail3.csv --seeds 3 \
#   --outdir {WORK}/outputs_event1_rain
# # -> metrics table now has a RainGRU row; fig_envelope.png; seed-range lines.

# %% Cell 6 — C1 ablation, Event 2 (the designed showcase — currently AUC 0.455 unconditioned)
# !python src/pipeline.py --mode real \
#   --source {WORK}/data/coherence_event2 --ref {WORK}/periyar2019_flood_ref.tif \
#   --rain {WORK}/rain_event2_tail3.csv --seeds 3 \
#   --outdir {WORK}/outputs_event2_rain

# %% Cell 7 — rain-conditioned cross-event transfer (both directions)
# !python src/pipeline.py --mode transfer \
#   --source  {WORK}/data/coherence        --ref  {WORK}/periyar2018_flood_ref_grid.tif \
#   --source2 {WORK}/data/coherence_event2 --ref2 {WORK}/periyar2019_flood_ref.tif \
#   --rain  {WORK}/rain_event1_tail3.csv --rain2 {WORK}/rain_event2_tail3.csv \
#   --outdir {WORK}/outputs_transfer_rain --ensemble 5 --epochs 20
# # Old results stay untouched in outputs_event*/outputs_transfer (unconditioned baselines).

# %% Cell 8 — collect everything for Claude
# import json
# for tag, path in [('EVENT1_RAIN', WORK + '/outputs_event1_rain/metrics.json'),
#                   ('EVENT2_RAIN', WORK + '/outputs_event2_rain/metrics.json'),
#                   ('TRANSFER_RAIN', WORK + '/outputs_transfer_rain/transfer.json')]:
#     try:
#         print('==', tag, '=='); print(json.dumps(json.load(open(path)), indent=2, default=float))
#     except Exception as e:
#         print(tag, 'missing:', e)

# OPTIONAL (sensitivity): re-run Cells 5-7 with *_total.csv instead of *_tail3.csv and
# compare — which rain covariate helps more is itself a reportable result.
# OPTIONAL (IMERG): NASA/GPM_L3/IMERG_V07 half-hourly, band 'precipitation' in mm/hr —
# sum(...)*0.5 = mm; slower to reduce; use as a robustness check later.
