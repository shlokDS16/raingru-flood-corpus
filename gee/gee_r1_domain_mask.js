// R1 E4 (Sikkim domain-restricted evaluation): the exact domain of the frozen reference script
// gee/sikkim2023_change_ref.js, exported on the grid of data/sikkim2023_change_ref.tif.
// Bands (0/1): domain = slope < 25 AND corridor (1 km circle around JRC GSW seasonality >= 10);
// slope_lt25; corridor; perm_water (seasonality >= 10, forced to 0 in the reference).
var aoi = ee.Geometry.Rectangle([88.35, 27.10, 88.75, 27.65]);
var sw = ee.Image('JRC/GSW1_4/GlobalSurfaceWater').select('seasonality');
var slope = ee.Terrain.slope(ee.Image('USGS/SRTMGL1_003'));
var corridor = sw.gte(10).focal_max(1000, 'circle', 'meters');
var slopeOk = slope.lt(25);
var domain = slopeOk.and(corridor);
var stack = domain.unmask(0).rename('domain')
  .addBands(slopeOk.unmask(0).rename('slope_lt25'))
  .addBands(corridor.unmask(0).rename('corridor'))
  .addBands(sw.gte(10).unmask(0).rename('perm_water')).toByte().clip(aoi);
Map.centerObject(aoi, 10);
Map.addLayer(domain.selfMask(), {palette: ['orange']}, 'domain');
Export.image.toDrive({image: stack, description: 'r1_sikkim_domain_frozen', folder: 'periyar',
  fileNamePrefix: 'r1_sikkim_domain_frozen', crs: 'EPSG:4326',
  crsTransform: [0.0007504690431519806, 0, 88.35, 0, -0.0007503410641200507, 27.65],
  dimensions: '533x733', maxPixels: 1e9});
