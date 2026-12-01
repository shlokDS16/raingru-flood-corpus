// Earth Engine script of the Sikkim 2023 surface-change reference (sikkim2023_change_ref).
// The export and the regridding to the study grid follow notebooks/step6_sikkim_cells.py.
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
var before = s1('2023-09-01','2023-09-21');
var after = s1('2023-10-05','2023-10-16');
var bF = before.focal_mean(50,'circle','meters');
var aF = after.focal_mean(50,'circle','meters');
var change = aF.subtract(bF).abs();
var raw = change.gt(DB_THRESH).rename('change');
var sw = ee.Image('JRC/GSW1_4/GlobalSurfaceWater').select('seasonality');
raw = raw.where(sw.gte(10), 0);
var slope = ee.Terrain.slope(ee.Image('USGS/SRTMGL1_003'));
var corridor = sw.gte(10).focal_max(1000, 'circle', 'meters'); // widened: 1 km of the mapped river
var dmg = raw.updateMask(slope.lt(25)).updateMask(corridor);
var conn = dmg.connectedPixelCount(25, true);
dmg = dmg.updateMask(conn.gt(2)).unmask(0).clip(aoi); // relaxed connectivity
print('FINAL fraction:', dmg.reduceRegion({reducer: ee.Reducer.mean(), geometry: aoi, scale: 80, maxPixels: 1e9}));
