# Step 4 (Colab) — EVENT 2 (Kerala 2019): order HyP3 coherence, crop to the SAME AOI grid,
# build a 2019 amplitude reference, and run the cross-event transfer (train-2018/test-2019 + reverse).
# Paste each "# %% Cell" block into a separate Google Colab cell.
# Verified against the live ASF API on 2026-08-25 (see header facts below).
#
# ── VERIFIED FACTS (ASF param search, Path 165, DESCENDING, AOI 76.28-76.52E / 10.00-10.22N) ──
#   * 2019 is Sentinel-1B ONLY on this path over the AOI. NO S1A (confirmed: 0 rows Jun-Sep 2019).
#     Event 1 (2018) was S1A -> Event 2 is a CROSS-SATELLITE comparison. S1A/S1B are cross-calibrated
#     on the same orbit tube; disclose it as a minor caveat (one sentence in the paper).
#   * No S1B on this path over the AOI between Oct 2018 and 2019-02-11, so the 2019 "normal" baseline
#     cannot reach back into 2018 -- which is GOOD (it would otherwise include the Aug-2018 flood and
#     poison the baseline). The window is therefore essentially data-forced.
#   * S1B dates available: 2019-02-11, 03-07, 03-19, 03-31, 04-12, 04-24, 05-06, 05-18, 05-30,
#     06-11, 06-23, 07-05, 07-17, 07-29, 08-10, 08-22.
#
# ── DESIGN (locked with the user 2026-08-25) ──
#   AOI/grid/path/processing = IDENTICAL to Event 1 (293H x 320W @ ~80 m, Path 165 DESC, 20x4 looks,
#   apply_water_mask=False). Same-AOI TEMPORAL transfer.
#   Training stack: 2019-03-07 -> 2019-08-10, 14 scenes, 13 consecutive 12-day pairs.
#     - 2019-02-11 dropped (24-day gap to 03-07 breaks the uniform 12-day cadence).
#     - 2019-08-22 EXCLUDED (post-event). IMPORTANT: load_stack() treats the lexically-LAST raster as
#       the co-event, so coherence_event2/ must END at coh_20190729_20190810 -- do NOT drop 08-22 in.
#   Co-event pair = 2019-07-29 -> 2019-08-10 (08-10 acquisition ~06:10 IST sits at the Aug 8-11 peak;
#     Ernakulam inundated, Kochi/Nedumbassery airport shut -- inside our AOI).
#
# ── HONEST CAVEATS to keep in view ──
#   * 2019 history is short (13 epochs vs Event-1's 37). So train-2018/test-2019 (A->B) is the STRONG,
#     headline direction; train-2019/test-2018 (B->A) trains on only ~4 window positions and will be
#     weaker -- report it honestly, do not hide it.
#   * The 2019 reference MUST be built with the SAME method as Event 1 (see Cell 8) or the transfer
#     comparison is not apples-to-apples.


# %% Cell 1 — install
# !pip -q install hyp3_sdk asf_search rasterio


# %% Cell 2 — mount Drive + Earthdata login (password hidden, not stored)
# from google.colab import drive
# drive.mount('/content/drive')
# import os, getpass
# WORK = '/content/drive/MyDrive/periyar'
# os.makedirs(WORK + '/data/coherence_event2', exist_ok=True)
# from hyp3_sdk import HyP3, Batch
# u = input('NASA Earthdata username: ')
# p = getpass.getpass('NASA Earthdata password: ')
# hyp3 = HyP3(username=u, password=p)
# print('Authenticated with HyP3.')


# %% Cell 3 — find the 2019 S1B scenes (Path 165, AOI) and build the 13 consecutive pairs
# import asf_search as asf
# wkt = "POLYGON((76.28 10.00,76.52 10.00,76.52 10.22,76.28 10.22,76.28 10.00))"
# # Uniform-cadence window (02-11 and 08-22 intentionally excluded; see header).
# ALLOWED = ['2019-03-07','2019-03-19','2019-03-31','2019-04-12','2019-04-24','2019-05-06',
#            '2019-05-18','2019-05-30','2019-06-11','2019-06-23','2019-07-05','2019-07-17',
#            '2019-07-29','2019-08-10']
# res = asf.search(platform=asf.PLATFORM.SENTINEL1, processingLevel=asf.PRODUCT_TYPE.SLC,
#                  beamMode='IW', flightDirection='DESCENDING', relativeOrbit=165,
#                  intersectsWith=wkt, start='2019-03-01', end='2019-08-11')
# by_date = {}
# for r in res:
#     name, d = r.properties['sceneName'], r.properties['startTime'][:10]
#     if name.startswith('S1B') and d in ALLOWED and d not in by_date:
#         by_date[d] = name
# scenes = [by_date[d] for d in sorted(by_date)]
# assert len(scenes) == 14, f'expected 14 S1B scenes, got {len(scenes)}: {sorted(by_date)}'
# pairs  = [(scenes[i], scenes[i+1]) for i in range(len(scenes)-1)]
# print(len(scenes), 'scenes;', len(pairs), 'pairs; co-event', pairs[-1][0][17:25], '->', pairs[-1][1][17:25])
# assert pairs[-1][0][17:25] == '20190729' and pairs[-1][1][17:25] == '20190810', 'co-event pair mismatch'


# %% Cell 4 — submit 13 InSAR jobs (80 m coherence), project 'periyar2019'
# jobs = Batch()
# for ref, sec in pairs:
#     jobs += hyp3.submit_insar_job(ref, sec, name='periyar2019', looks='20x4', apply_water_mask=False)
# print('Submitted', len(jobs), 'jobs.')   # expect 13


# %% Cell 5 — (after ~1 h; re-run Cells 1-2 first if a new session) wait + get succeeded
# batch = hyp3.find_jobs(name='periyar2019')
# batch = hyp3.watch(batch)
# succeeded = hyp3.find_jobs(name='periyar2019', status_code='SUCCEEDED')
# print(len(succeeded), 'succeeded of', len(batch))


# %% Cell 6 — download, extract *_corr.tif, reproject/crop to the SAME AOI grid, save to Drive
# # Grid is byte-identical to Event 1: lon 76.28-76.52, lat 10.00-10.22, res 0.00075 -> W=320, H=293.
# import glob, zipfile, shutil, re, os, numpy as np, rasterio
# from rasterio.warp import reproject, Resampling
# from rasterio.transform import from_bounds
# OUT = WORK + '/data/coherence_event2'; os.makedirs(OUT, exist_ok=True); TMP = '/content/tmp2'
# lon_min, lon_max, lat_min, lat_max = 76.28, 76.52, 10.00, 10.22; grid_res = 0.00075
# W = round((lon_max-lon_min)/grid_res); H = round((lat_max-lat_min)/grid_res)   # 320 x 293
# dst_transform = from_bounds(lon_min, lat_min, lon_max, lat_max, W, H); dst_crs = 'EPSG:4326'
# n = 0
# for job in succeeded:
#     if os.path.isdir(TMP): shutil.rmtree(TMP)
#     os.makedirs(TMP, exist_ok=True)
#     zips = job.download_files(TMP)
#     for z in zips:
#         with zipfile.ZipFile(z) as zf: zf.extractall(TMP)
#     corr = glob.glob(TMP + '/**/*_corr.tif', recursive=True)
#     if not corr: print('WARN: no _corr.tif'); continue
#     src_path = corr[0]; d = re.findall(r'(\d{8})T', os.path.basename(src_path))
#     name = f'coh_{d[0]}_{d[1]}_corr.tif'; dst = np.zeros((H, W), np.float32)
#     with rasterio.open(src_path) as src:
#         reproject(rasterio.band(src, 1), dst, src_transform=src.transform, src_crs=src.crs,
#                   dst_transform=dst_transform, dst_crs=dst_crs, src_nodata=0, dst_nodata=0,
#                   resampling=Resampling.bilinear)
#     with rasterio.open(OUT + '/' + name, 'w', driver='GTiff', height=H, width=W, count=1,
#                        dtype='float32', crs=dst_crs, transform=dst_transform, nodata=0) as o:
#         o.write(dst, 1)
#     n += 1; print('saved', name)
# shutil.rmtree(TMP, ignore_errors=True); print('DONE:', n, '-> expect 13 rasters in', OUT)


# %% Cell 7 — sanity check (must be 13 rasters, 293x320, last = co-event 0729_0810)
# import glob, rasterio, numpy as np, matplotlib.pyplot as plt
# fs = sorted(glob.glob(WORK + '/data/coherence_event2/*_corr.tif')); print(len(fs), 'rasters')
# print('LAST (=co_index):', os.path.basename(fs[-1]))   # must be coh_20190729_20190810_corr.tif
# with rasterio.open(fs[-1]) as s: a = s.read(1)
# print('co-event', a.shape, s.crs, 'range %.2f-%.2f mean %.2f' % (np.nanmin(a), np.nanmax(a), np.nanmean(a)))
# plt.imshow(a, vmin=0, vmax=1, cmap='gray'); plt.colorbar(); plt.title('Event-2 co-event coherence'); plt.show()


# %% Cell 8 — 2019 amplitude REFERENCE  ⚠️ CONSISTENCY GATE
# The transfer comparison is only valid if the 2019 reference is built with the SAME method as the
# Event-1 reference (periyar2018_flood_ref.tif, GEE UN-SPIDER S1-GRD VH, ratio>threshold + JRC +
# slope<5% + connectivity). DO NOT invent a new method here.
#   -> Reuse your EXACT Event-1 GEE script, changing ONLY the dates:
#        before = a DRY pre-flood window in 2019 (mirror your Event-1 'before' window, e.g. ~2019-07-01..07-29)
#        after  = the FLOOD window (~2019-08-08..08-12, centred on the 08-10 acquisition)
#      Keep the SAME polarization (VH), pass (DESCENDING), threshold, JRC mask, slope mask, connectivity,
#      and the SAME export region/scale as Event 1. Export as 'periyar2019_flood_S1.tif' to Drive/periyar.
#   -> (Send Shlok/Claude your Event-1 GEE script and it will be turned into the exact 2019 version and
#      both archived for the Data Availability Statement.)


# %% Cell 9 — force the 2019 reference onto the SAME 293x320 grid as coherence_event2
# # _load_ref() in pipeline.py reads the ref as-is (no resampling) and compares it to the H x W stack,
# # so the reference raster MUST already be exactly 293 x 320 on the AOI grid. Use MODE resampling
# # (never bilinear on a label mask).
# import os, numpy as np, rasterio
# from rasterio.warp import reproject, Resampling
# from rasterio.transform import from_bounds
# SRC = WORK + '/periyar2019_flood_S1.tif'; DST_PATH = WORK + '/periyar2019_flood_ref.tif'
# lon_min, lon_max, lat_min, lat_max = 76.28, 76.52, 10.00, 10.22; grid_res = 0.00075
# W = round((lon_max-lon_min)/grid_res); H = round((lat_max-lat_min)/grid_res)   # 320 x 293
# dst_transform = from_bounds(lon_min, lat_min, lon_max, lat_max, W, H)
# dst = np.zeros((H, W), np.float32)
# with rasterio.open(SRC) as src:
#     reproject(rasterio.band(src, 1), dst, src_transform=src.transform, src_crs=src.crs,
#               dst_transform=dst_transform, dst_crs='EPSG:4326', src_nodata=0, dst_nodata=0,
#               resampling=Resampling.mode)
# with rasterio.open(DST_PATH, 'w', driver='GTiff', height=H, width=W, count=1, dtype='float32',
#                    crs='EPSG:4326', transform=dst_transform, nodata=0) as o:
#     o.write((dst > 0).astype('float32'), 1)
# print('wrote', DST_PATH, dst.shape, 'flooded fraction %.3f' % float((dst > 0).mean()))


# %% Cell 10 — refresh code on /content (picks up the figures.py legend fix + any local edits)
# import shutil, os
# SRC_CODE = WORK + '/periyar_ccd_rnn'          # your Drive copy of the repo (re-sync it from local first)
# DST_CODE = '/content/periyar_ccd_rnn'
# if os.path.isdir(DST_CODE): shutil.rmtree(DST_CODE)
# shutil.copytree(SRC_CODE, DST_CODE)
# print('code at', DST_CODE)


# %% Cell 11 — REAL cross-event transfer (train-2018/test-2019 AND train-2019/test-2018)
# %cd /content/periyar_ccd_rnn
# !python src/pipeline.py --mode transfer \
#   --source  {WORK}/data/coherence         --ref  {WORK}/periyar2018_flood_ref.tif \
#   --source2 {WORK}/data/coherence_event2  --ref2 {WORK}/periyar2019_flood_ref.tif \
#   --outdir  {WORK}/outputs_transfer --ensemble 5 --epochs 20
# # -> outputs_transfer/transfer.json  (A_to_B = train2018/test2019 ; B_to_A = train2019/test2018)
# #    + transfer_A_to_B.png / transfer_B_to_A.png
# # NOTE: keep model.hidden in config.yaml the SAME as your locked Event-1 run so the comparison is fair.


# %% Cell 12 — (optional) Event-2 WITHIN-event run, for the results table alongside Event-1
# # Honest caveat: only ~4 training-window positions (13 epochs), so this is expected to be weak/unstable.
# !python src/pipeline.py --mode real \
#   --source {WORK}/data/coherence_event2 --ref {WORK}/periyar2019_flood_ref.tif \
#   --outdir {WORK}/outputs_event2
# # -> outputs_event2/metrics.json + fig_*.png


# %% Cell 13 — collect the numbers to send back for drafting
# import json
# for tag, path in [('EVENT1', WORK + '/outputs_event1/metrics.json'),
#                   ('EVENT2', WORK + '/outputs_event2/metrics.json'),
#                   ('TRANSFER', WORK + '/outputs_transfer/transfer.json')]:
#     try:
#         print('==', tag, '=='); print(json.dumps(json.load(open(path)), indent=2, default=float))
#     except Exception as e:
#         print(tag, 'not found yet:', e)
