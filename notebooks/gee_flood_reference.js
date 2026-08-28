// ============================================================================
// Sentinel-1 GRD flood-extent REFERENCE (UN-SPIDER recommended practice)
// Independent amplitude ground truth for the coherence-time-series damage proxy.
//
// INTEGRITY NOTE: Event 1 (2018) and Event 2 (2019) use the SAME algorithm and
// the SAME parameters (POL=VH, PASS=DESCENDING, THRESH=1.25, focal_mean(50),
// dB-domain after/before ratio, JRC seasonality>=10 permanent-water removal,
// slope<5 deg, connectedPixelCount(25)>8, export scale=80 m, EPSG:4326).
// ONLY the before/after date windows differ — shifted 11 days earlier for 2019
// to match that event's flood timing (co-event S1 acquisition 2019-08-10 vs
// 2018-08-21). This keeps the two events' ground truths methodologically
// identical so the cross-event transfer comparison is apples-to-apples.
//
// Both exports land in Google Drive folder 'periyar'. Event-1 file was
// periyar2018_flood_ref.tif; Event-2 file is periyar2019_flood_S1.tif (then
// regridded to the 293x320 coherence grid by Colab Cell 9 -> periyar2019_flood_ref.tif).
// GEE's scale=80 m export does NOT match our 0.00075-deg (293x320) grid, which is
// why the Colab regrid step (mode-resampling) is required for BOTH events.
// ============================================================================

var aoi = ee.Geometry.Rectangle([76.28, 10.00, 76.52, 10.22]);
Map.centerObject(aoi, 11);

var POL = 'VH', PASS = 'DESCENDING', THRESH = 1.25;   // VH = best for flood; match our track geometry

function s1(d1, d2){
  return ee.ImageCollection('COPERNICUS/S1_GRD')
    .filter(ee.Filter.eq('instrumentMode','IW'))
    .filter(ee.Filter.listContains('transmitterReceiverPolarisation', POL))
    .filter(ee.Filter.eq('orbitProperties_pass', PASS))
    .filterBounds(aoi).select(POL).filterDate(d1, d2).mosaic().clip(aoi);
}

function floodRef(before, after){
  var bF = before.focal_mean(50,'circle','meters');   // speckle smoothing
  var aF = after.focal_mean(50,'circle','meters');
  var ratio = aF.divide(bF);                    // dB-domain after/before: flood => backscatter drop => ratio > 1
  var flood = ratio.gt(THRESH).rename('flood');
  var sw = ee.Image('JRC/GSW1_4/GlobalSurfaceWater').select('seasonality');
  flood = flood.where(sw.gte(10), 0);                          // drop permanent water
  var slope = ee.Terrain.slope(ee.Image('USGS/SRTMGL1_003'));
  flood = flood.updateMask(slope.lt(5));                       // drop steep slopes
  var conn = flood.connectedPixelCount(25, true);
  flood = flood.updateMask(conn.gt(8)).unmask(0).clip(aoi);   // drop isolated speckle
  return flood;
}

// ---- pick ONE event by (un)commenting -------------------------------------

// ===== EVENT 1 — Periyar 2018 (as run 2026-08-24) =====
// var before = s1('2018-07-01','2018-08-05');   // dry, pre-flood
// var after  = s1('2018-08-16','2018-08-25');   // flood (Aug 21 acquisition falls here)
// var DESC = 'periyar2018_flood_ref';

// ===== EVENT 2 — Kerala 2019 (same method; windows shifted -11 days) =====
var before = s1('2019-06-20','2019-08-01');   // dry, pre-flood (S1B 06-23,07-05,07-17,07-29)
var after  = s1('2019-08-05','2019-08-14');   // flood (Aug 10 S1B acquisition falls here; peak Aug 8-11)
var DESC = 'periyar2019_flood_S1';

var flood = floodRef(before, after);

// quick diagnostic: flooded fraction over the AOI (Event-1 was ~0.045; 2019 may legitimately differ)
var frac = flood.reduceRegion({reducer: ee.Reducer.mean(), geometry: aoi, scale: 80, maxPixels: 1e9});
print('flooded fraction (AOI, scale 80m):', frac);

Map.addLayer(after.focal_mean(50,'circle','meters'), {min:-25, max:0}, 'S1 after VH (dB)');
Map.addLayer(flood.selfMask(), {palette:['red']}, 'Flood extent');

Export.image.toDrive({
  image: flood.toByte(), description: DESC,
  folder: 'periyar', region: aoi, scale: 80, crs: 'EPSG:4326', maxPixels: 1e9
});
