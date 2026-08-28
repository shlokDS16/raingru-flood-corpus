# Step 2 (Colab) — order HyP3 coherence for Event 1 (Periyar 2018) and crop to the AOI.
# Paste each "# %% Cell" block into a separate Google Colab cell. GPU not needed for Step 2.
# Verified against the current hyp3-sdk / ASF docs on 2026-08-24.
#
# Event 1: Sentinel-1 descending Path 165; 38 S1A scenes 2017-06-03..2018-08-21;
# 37 consecutive pairs; co-event pair = 2018-08-09 -> 2018-08-21.

# %% Cell 1 — install
# !pip -q install hyp3_sdk asf_search rasterio

# %% Cell 2 — mount Drive + Earthdata login (password hidden, not stored)
# from google.colab import drive
# drive.mount('/content/drive')
# import os, getpass
# WORK = '/content/drive/MyDrive/periyar'
# os.makedirs(WORK + '/data/coherence', exist_ok=True)
# from hyp3_sdk import HyP3, Batch
# u = input('NASA Earthdata username: ')
# p = getpass.getpass('NASA Earthdata password: ')
# hyp3 = HyP3(username=u, password=p)
# print('Authenticated with HyP3.')

# %% Cell 3 — find scenes (Path 165, AOI) and build 37 consecutive pairs
# import asf_search as asf
# wkt = "POLYGON((76.28 10.00,76.52 10.00,76.52 10.22,76.28 10.22,76.28 10.00))"
# res = asf.search(platform=asf.PLATFORM.SENTINEL1, processingLevel=asf.PRODUCT_TYPE.SLC,
#                  beamMode='IW', flightDirection='DESCENDING', relativeOrbit=165,
#                  intersectsWith=wkt, start='2017-06-01', end='2018-08-22')
# by_date = {}
# for r in res:
#     name, d = r.properties['sceneName'], r.properties['startTime'][:10]
#     if name.startswith('S1A') and d not in by_date:
#         by_date[d] = name
# scenes = [by_date[d] for d in sorted(by_date)]
# pairs  = [(scenes[i], scenes[i+1]) for i in range(len(scenes)-1)]
# print(len(scenes), 'scenes;', len(pairs), 'pairs; co-event', pairs[-1][0][17:25], pairs[-1][1][17:25])

# %% Cell 4 — submit 37 InSAR jobs (80 m coherence)
# jobs = Batch()
# for ref, sec in pairs:
#     jobs += hyp3.submit_insar_job(ref, sec, name='periyar2018', looks='20x4', apply_water_mask=False)
# print('Submitted', len(jobs), 'jobs.')

# %% Cell 5 — (after ~1 h; re-run Cells 1-2 first if new session) wait + get succeeded
# batch = hyp3.find_jobs(name='periyar2018')
# batch = hyp3.watch(batch)
# succeeded = hyp3.find_jobs(name='periyar2018', status_code='SUCCEEDED')
# print(len(succeeded), 'succeeded of', len(batch))

# %% Cell 6 — download, extract *_corr.tif, reproject/crop to the common AOI grid, save to Drive
# import glob, zipfile, shutil, re, numpy as np, rasterio
# from rasterio.warp import reproject, Resampling
# from rasterio.transform import from_bounds
# OUT = WORK + '/data/coherence'; os.makedirs(OUT, exist_ok=True); TMP = '/content/tmp'
# lon_min, lon_max, lat_min, lat_max = 76.28, 76.52, 10.00, 10.22; res = 0.00075
# W = round((lon_max-lon_min)/res); H = round((lat_max-lat_min)/res)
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
# shutil.rmtree(TMP, ignore_errors=True); print('DONE:', n, '->', OUT)

# %% Cell 7 — sanity check
# import glob, rasterio, numpy as np, matplotlib.pyplot as plt
# fs = sorted(glob.glob(WORK + '/data/coherence/*_corr.tif')); print(len(fs), 'rasters')
# with rasterio.open(fs[-1]) as s: a = s.read(1)
# print('co-event', a.shape, s.crs, 'range %.2f-%.2f mean %.2f' % (np.nanmin(a), np.nanmax(a), np.nanmean(a)))
# plt.imshow(a, vmin=0, vmax=1, cmap='gray'); plt.colorbar(); plt.show()

# NOTE: For EVENT 2 (Kerala 2019) repeat Cells 3-7 with the 2019 date range + that event's
# co-event pair, saving to WORK + '/data/coherence_event2'.
