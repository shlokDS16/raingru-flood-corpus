# Step 6 (Colab, NO GPU needed) — EVENT 3 = SIKKIM Oct-2023 GLOF (Teesta-III dam DESTROYED).
# The Path-B flagship: a real dam-destruction damage-proxy along the Chungthang->Rangpo corridor.
# Data fetch runs on Colab CPU (quota-free); model training runs on the local RTX 5070 Ti.
#
# ── VERIFIED FACTS (ASF param API 2026-08-26) ──
#   * S1A Path 114 ASCENDING covers the Teesta AOI with a PERFECT 12-day archive:
#     55 consecutive dates 2022-01-04 -> 2023-10-14, zero gaps (two full monsoon seasons —
#     exactly what the C1 result says the conditioned model needs).
#   * Co-event pair = 2023-10-02 -> 2023-10-14 (GLOF hit Chungthang ~00:30 IST Oct 4;
#     2-day pre-event latency — better than Al-Lith's 8 days).
#   * Alternates exist (P12 ASC 09-25->10-07; P48 DESC 09-28->10-10) for a later
#     multi-geometry robustness check; primary = P114.
#   * Event: ~50 Mm3 GLOF from South Lhonak Lake; 60-m Teesta-III dam at Chungthang destroyed;
#     damage corridor 385 km (Science 2025, 10.1126/science.ads2659). NRSC mapped it
#     (RISAT + S1); products on Bhuvan/NDEM (GIS layers behind NDEM login; PDFs public).
#
# ── DESIGN ──
#   AOI: Teesta valley corridor Chungthang->Rangpo: lon 88.35-88.75 E, lat 27.10-27.65 N.
#   Grid: EPSG:4326 @ 0.00075 deg (~80 m) -> W=533, H=733 (same recipe as Kerala).
#   Stack: ALL 55 scenes -> 54 consecutive pairs, project 'sikkim2023', looks 20x4,
#   apply_water_mask=False. HyP3 cost ~540-810 credits (quota 8000/mo — fits easily).
#   Mountain terrain (layover/shadow) is EXPECTED to be low-baseline-coherence — the
#   applicability envelope (C2) handles it by design; valley floor is the signal zone.
#
# ── REFERENCE (GLOF-specific, honest) ──
#   A flash flood recedes in hours: damage = scour/debris/destroyed structures, NOT standing
#   water. So the S1-GRD reference uses ABSOLUTE dB change (|after-before| > 3 dB, either
#   direction) rather than the water-ratio — labeled a "surface-change reference" in the paper,
#   cross-observable vs coherence exactly like Kerala. Same JRC/slope/connectivity refinements
#   (slope<5 deliberately restricts to the valley floor, where towns and the dam are).
#   SANITY GATE before use: corridor shape must trace the Teesta + fraction must be small;
#   cross-check qualitatively against the public NRSC map. If it fails, we revisit.

# %% Cell 1 — install + Earthdata login
# !pip -q install hyp3_sdk asf_search rasterio
# from google.colab import drive
# drive.mount('/content/drive')
# import os, getpass
# WORK = '/content/drive/MyDrive/periyar'          # keep everything in the same project folder
# os.makedirs(WORK + '/data/coherence_sikkim', exist_ok=True)
# from hyp3_sdk import HyP3, Batch
# u = input('NASA Earthdata username: ')
# p = getpass.getpass('NASA Earthdata password: ')
# hyp3 = HyP3(username=u, password=p)
# print('Authenticated with HyP3.')

# %% Cell 2 — find the 55 P114 ASC scenes and build 54 consecutive pairs
# import asf_search as asf
# wkt = "POLYGON((88.35 27.10,88.75 27.10,88.75 27.65,88.35 27.65,88.35 27.10))"
# res = asf.search(platform=asf.PLATFORM.SENTINEL1, processingLevel=asf.PRODUCT_TYPE.SLC,
#                  beamMode='IW', flightDirection='ASCENDING', relativeOrbit=114,
#                  intersectsWith=wkt, start='2022-01-01', end='2023-10-15')
# by_date = {}
# for r in res:
#     name, d = r.properties['sceneName'], r.properties['startTime'][:10]
#     if name.startswith('S1A') and d not in by_date:
#         by_date[d] = name
# scenes = [by_date[d] for d in sorted(by_date)]
# assert len(scenes) == 55, f'expected 55 scenes, got {len(scenes)}'
# pairs = [(scenes[i], scenes[i+1]) for i in range(len(scenes)-1)]
# print(len(scenes), 'scenes;', len(pairs), 'pairs; co-event', pairs[-1][0][17:25], '->', pairs[-1][1][17:25])
# assert pairs[-1][0][17:25] == '20231002' and pairs[-1][1][17:25] == '20231014', 'co-event mismatch'

# %% Cell 3 — submit 54 InSAR jobs (project 'sikkim2023')
# jobs = Batch()
# for ref, sec in pairs:
#     jobs += hyp3.submit_insar_job(ref, sec, name='sikkim2023', looks='20x4', apply_water_mask=False)
# print('Submitted', len(jobs), 'jobs.')     # expect 54; ~540-810 credits

# %% Cell 4 — (after ~1-2 h; re-run Cell 1 first if new session) wait + collect
# batch = hyp3.find_jobs(name='sikkim2023')
# batch = hyp3.watch(batch)
# succeeded = hyp3.find_jobs(name='sikkim2023', status_code='SUCCEEDED')
# print(len(succeeded), 'succeeded of', len(batch))

# %% Cell 5 — download, extract *_corr.tif, crop to the SIKKIM grid (533x733 @ ~80 m)
# import glob, zipfile, shutil, re, os, numpy as np, rasterio
# from rasterio.warp import reproject, Resampling
# from rasterio.transform import from_bounds
# OUT = WORK + '/data/coherence_sikkim'; os.makedirs(OUT, exist_ok=True); TMP = '/content/tmp3'
# lon_min, lon_max, lat_min, lat_max = 88.35, 88.75, 27.10, 27.65; grid_res = 0.00075
# W = round((lon_max-lon_min)/grid_res); H = round((lat_max-lat_min)/grid_res)   # 533 x 733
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
# shutil.rmtree(TMP, ignore_errors=True); print('DONE:', n, '-> expect 54 rasters in', OUT)

# %% Cell 6 — sanity (54 rasters, 733x533, last = coh_20231002_20231014)
# import glob, rasterio, numpy as np, matplotlib.pyplot as plt, os
# fs = sorted(glob.glob(WORK + '/data/coherence_sikkim/*_corr.tif')); print(len(fs), 'rasters')
# print('LAST (=co_index):', os.path.basename(fs[-1]))
# with rasterio.open(fs[-1]) as s: a = s.read(1)
# print('co-event', a.shape, 'range %.2f-%.2f mean %.2f' % (np.nanmin(a), np.nanmax(a), np.nanmean(a)))
# plt.figure(figsize=(5,7)); plt.imshow(a, vmin=0, vmax=1, cmap='gray'); plt.colorbar(); plt.show()
# # Expect LOW mean coherence overall (mountains) with a visible valley structure.

# %% Cell 7 — CHIRPS rain series for the Sikkim stack (same convention as Kerala)
# import ee, datetime
# ee.Authenticate(); ee.Initialize(project='periyar-ee')
# import glob, re, os
# aoi = ee.Geometry.Rectangle([88.35, 27.10, 88.75, 27.65])
# chirps = ee.ImageCollection('UCSB-CHG/CHIRPS/DAILY').select('precipitation')
# def aoi_sum_mm(d0, d1):
#     v = chirps.filterDate(d0, d1).sum().reduceRegion(ee.Reducer.mean(), aoi, 5566).get('precipitation').getInfo()
#     return 0.0 if v is None else float(v)
# fs = sorted(glob.glob(WORK + '/data/coherence_sikkim/coh_*_corr.tif'))
# rows = []
# for i, f in enumerate(fs):
#     a, b = re.findall(r'(\d{8})', os.path.basename(f))[:2]
#     fmt = lambda d: f'{d[:4]}-{d[4:6]}-{d[6:8]}'
#     A, B = fmt(a), fmt(b)
#     t0 = (datetime.date.fromisoformat(B) - datetime.timedelta(days=3)).isoformat()
#     tot, tl = aoi_sum_mm(A, B), aoi_sum_mm(t0, B)
#     rows.append((f'{A}_{B}', tot, tl))
#     print(f'{i+1:2d}/{len(fs)}  {A}->{B}  total={tot:7.1f}  tail3={tl:6.1f}')
# for suffix, idx in [('total', 1), ('tail3', 2)]:
#     with open(f'{WORK}/rain_sikkim_{suffix}.csv', 'w') as fo:
#         fo.write('pair,rain_mm\n')
#         for r in rows: fo.write(f'{r[0]},{r[idx]:.2f}\n')
# print('wrote rain_sikkim_total.csv + rain_sikkim_tail3.csv')

# %% Cell 8 — GEE Code Editor (JavaScript) — Sikkim SURFACE-CHANGE reference
# Paste into code.earthengine.google.com. GLOF adaptation of the Kerala script:
# ABSOLUTE dB change (scour lowers, debris raises backscatter), ASCENDING pass (matches
# the P114 coherence geometry), same JRC/slope/connectivity refinements.
'''
var aoi = ee.Geometry.Rectangle([88.35, 27.10, 88.75, 27.65]);
Map.centerObject(aoi, 10);
var POL = 'VH', PASS = 'ASCENDING', DB_THRESH = 3.0;
function s1(d1, d2){
  return ee.ImageCollection('COPERNICUS/S1_GRD')
    .filter(ee.Filter.eq('instrumentMode','IW'))
    .filter(ee.Filter.listContains('transmitterReceiverPolarisation', POL))
    .filter(ee.Filter.eq('orbitProperties_pass', PASS))
    .filterBounds(aoi).select(POL).filterDate(d1, d2).mosaic().clip(aoi);
}
var before = s1('2023-09-01','2023-10-02');   // pre-GLOF (monsoon-tail state)
var after  = s1('2023-10-05','2023-10-16');   // post-GLOF (P12 10-07 + P114 10-14 ASC)
var bF = before.focal_mean(50,'circle','meters');
var aF = after.focal_mean(50,'circle','meters');
var change = aF.subtract(bF).abs();           // |dB difference| = surface change either way
var dmg = change.gt(DB_THRESH).rename('change');
var sw = ee.Image('JRC/GSW1_4/GlobalSurfaceWater').select('seasonality');
dmg = dmg.where(sw.gte(10), 0);
var slope = ee.Terrain.slope(ee.Image('USGS/SRTMGL1_003'));
dmg = dmg.updateMask(slope.lt(5));            // valley floor only — deliberate
var conn = dmg.connectedPixelCount(25, true);
dmg = dmg.updateMask(conn.gt(4)).unmask(0).clip(aoi);
var frac = dmg.reduceRegion({reducer: ee.Reducer.mean(), geometry: aoi, scale: 80, maxPixels: 1e9});
print('changed fraction (AOI, 80m):', frac);  // SANITY: small, corridor-shaped along the Teesta
Map.addLayer(aF, {min:-25, max:0}, 'S1 after VH (dB)');
Map.addLayer(dmg.selfMask(), {palette:['red']}, 'Surface change');
Export.image.toDrive({image: dmg.toByte(), description: 'sikkim2023_change_S1',
  folder: 'periyar', region: aoi, scale: 80, crs: 'EPSG:4326', maxPixels: 1e9});
'''
# SANITY GATE: the red layer must trace the Teesta corridor (Chungthang -> Singtam -> Rangpo)
# and the fraction should be small (order 0.01-0.05). Screenshot + fraction back to Claude
# BEFORE using it. Cross-check the shape against the public NRSC Sikkim-2023 map.

# %% Cell 9 — regrid the reference to the 733x533 stack grid (Colab or local)
# import numpy as np, rasterio
# from rasterio.warp import reproject, Resampling
# from rasterio.transform import from_bounds
# SRC = WORK + '/sikkim2023_change_S1.tif'; DST_PATH = WORK + '/sikkim2023_change_ref.tif'
# lon_min, lon_max, lat_min, lat_max = 88.35, 88.75, 27.10, 27.65; grid_res = 0.00075
# W = round((lon_max-lon_min)/grid_res); H = round((lat_max-lat_min)/grid_res)
# dst_transform = from_bounds(lon_min, lat_min, lon_max, lat_max, W, H)
# dst = np.zeros((H, W), np.float32)
# with rasterio.open(SRC) as src:
#     reproject(rasterio.band(src, 1), dst, src_transform=src.transform, src_crs=src.crs,
#               dst_transform=dst_transform, dst_crs='EPSG:4326', src_nodata=0, dst_nodata=0,
#               resampling=Resampling.mode)
# with rasterio.open(DST_PATH, 'w', driver='GTiff', height=H, width=W, count=1, dtype='float32',
#                    crs='EPSG:4326', transform=dst_transform, nodata=0) as o:
#     o.write((dst > 0).astype('float32'), 1)
# print('wrote', DST_PATH, dst.shape, 'changed fraction %.4f' % float((dst > 0).mean()))

# ── THEN: download to the LOCAL repo (data/coherence_sikkim/, data/sikkim2023_change_ref.tif,
#    data/rain_sikkim_tail3.csv) and run on the RTX 5070 Ti:
#
#   python src/pipeline.py --mode real --source data/coherence_sikkim \
#     --ref data/sikkim2023_change_ref.tif --rain data/rain_sikkim_tail3.csv \
#     --seeds 3 --outdir outputs_sikkim_rain
#
#   # cross-event transfer vs Kerala 2018 (train on 37-epoch Kerala archive, test on Sikkim + reverse):
#   python src/pipeline.py --mode transfer --source data/coherence \
#     --ref data/periyar2018_flood_ref_grid.tif --source2 data/coherence_sikkim \
#     --ref2 data/sikkim2023_change_ref.tif --rain data/rain_event1_tail3.csv \
#     --rain2 data/rain_sikkim_tail3.csv --outdir outputs_transfer_sikkim --ensemble 5 --epochs 20
