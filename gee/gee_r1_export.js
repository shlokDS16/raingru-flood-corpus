// Earth Engine script for two exports added in the revision (CHIRPS pair rainfall; Sikkim terrain and water masks).
// Paste into https://code.earthengine.google.com (new script), click Run, then open the Tasks tab and click RUN on
// the two tasks (r1_chirps_pair_rain and r1_sikkim_domain_masks). Both files land in your Google Drive folder "periyar".
// Same conventions as the original notebooks (step5/step6/step7/step8 Cell 7): CHIRPS daily, AOI mean at 5566 m,
// total = sum over [first date, second date), tail3 = sum over [second date - 3 days, second date).
// Kerala 2018 (event1) is included only as a check: its totals already exist, so the export must reproduce them.

var EVENTS = {
  sikkim: {bbox: [88.35, 27.1, 88.75, 27.65], pairs: [["2022-01-04", "2022-01-16"], ["2022-01-16", "2022-01-28"], ["2022-01-28", "2022-02-09"], ["2022-02-09", "2022-02-21"], ["2022-02-21", "2022-03-05"], ["2022-03-05", "2022-03-17"], ["2022-03-17", "2022-03-29"], ["2022-03-29", "2022-04-10"], ["2022-04-10", "2022-04-22"], ["2022-04-22", "2022-05-04"], ["2022-05-04", "2022-05-16"], ["2022-05-16", "2022-05-28"], ["2022-05-28", "2022-06-09"], ["2022-06-09", "2022-06-21"], ["2022-06-21", "2022-07-03"], ["2022-07-03", "2022-07-15"], ["2022-07-15", "2022-07-27"], ["2022-07-27", "2022-08-08"], ["2022-08-08", "2022-08-20"], ["2022-08-20", "2022-09-01"], ["2022-09-01", "2022-09-13"], ["2022-09-13", "2022-09-25"], ["2022-09-25", "2022-10-07"], ["2022-10-07", "2022-10-19"], ["2022-10-19", "2022-10-31"], ["2022-10-31", "2022-11-12"], ["2022-11-12", "2022-11-24"], ["2022-11-24", "2022-12-06"], ["2022-12-06", "2022-12-18"], ["2022-12-18", "2022-12-30"], ["2022-12-30", "2023-01-11"], ["2023-01-11", "2023-01-23"], ["2023-01-23", "2023-02-04"], ["2023-02-04", "2023-02-16"], ["2023-02-16", "2023-02-28"], ["2023-02-28", "2023-03-12"], ["2023-03-12", "2023-03-24"], ["2023-03-24", "2023-04-05"], ["2023-04-05", "2023-04-17"], ["2023-04-17", "2023-04-29"], ["2023-04-29", "2023-05-11"], ["2023-05-11", "2023-05-23"], ["2023-05-23", "2023-06-04"], ["2023-06-04", "2023-06-16"], ["2023-06-16", "2023-06-28"], ["2023-06-28", "2023-07-10"], ["2023-07-10", "2023-07-22"], ["2023-07-22", "2023-08-03"], ["2023-08-03", "2023-08-15"], ["2023-08-15", "2023-08-27"], ["2023-08-27", "2023-09-08"], ["2023-09-08", "2023-09-20"], ["2023-09-20", "2023-10-02"], ["2023-10-02", "2023-10-14"]]},
  hyd: {bbox: [78.3, 17.25, 78.7, 17.5], pairs: [["2020-05-18", "2020-05-30"], ["2020-05-30", "2020-06-11"], ["2020-06-11", "2020-06-23"], ["2020-06-23", "2020-07-05"], ["2020-07-05", "2020-07-17"], ["2020-07-17", "2020-07-29"], ["2020-07-29", "2020-08-10"], ["2020-08-10", "2020-08-22"], ["2020-08-22", "2020-09-03"], ["2020-09-03", "2020-09-15"], ["2020-09-15", "2020-09-27"], ["2020-09-27", "2020-10-09"], ["2020-10-09", "2020-10-21"]]},
  assam: {bbox: [91.0, 26.2, 91.6, 26.6], pairs: [["2019-08-26", "2019-09-07"], ["2019-09-07", "2019-09-19"], ["2019-09-19", "2019-10-01"], ["2019-10-01", "2019-10-13"], ["2019-10-13", "2019-10-25"], ["2019-10-25", "2019-11-06"], ["2019-11-06", "2019-11-18"], ["2019-11-18", "2019-11-30"], ["2019-11-30", "2019-12-12"], ["2019-12-12", "2019-12-24"], ["2019-12-24", "2020-01-05"], ["2020-01-05", "2020-01-17"], ["2020-01-17", "2020-01-29"], ["2020-01-29", "2020-02-10"], ["2020-02-10", "2020-02-22"], ["2020-02-22", "2020-03-05"], ["2020-03-05", "2020-03-17"], ["2020-03-17", "2020-03-29"], ["2020-03-29", "2020-04-10"], ["2020-04-10", "2020-04-22"], ["2020-04-22", "2020-05-04"], ["2020-05-04", "2020-05-16"], ["2020-05-16", "2020-05-28"], ["2020-05-28", "2020-06-09"], ["2020-06-09", "2020-06-21"], ["2020-06-21", "2020-07-03"], ["2020-07-03", "2020-07-15"]]},
  event1: {bbox: [76.28, 10.0, 76.52, 10.22], pairs: [["2017-06-03", "2017-06-15"], ["2017-06-15", "2017-06-27"], ["2017-06-27", "2017-07-09"], ["2017-07-09", "2017-07-21"], ["2017-07-21", "2017-08-02"], ["2017-08-02", "2017-08-14"], ["2017-08-14", "2017-08-26"], ["2017-08-26", "2017-09-07"], ["2017-09-07", "2017-09-19"], ["2017-09-19", "2017-10-01"], ["2017-10-01", "2017-10-13"], ["2017-10-13", "2017-10-25"], ["2017-10-25", "2017-11-06"], ["2017-11-06", "2017-11-18"], ["2017-11-18", "2017-11-30"], ["2017-11-30", "2017-12-12"], ["2017-12-12", "2017-12-24"], ["2017-12-24", "2018-01-05"], ["2018-01-05", "2018-01-17"], ["2018-01-17", "2018-01-29"], ["2018-01-29", "2018-02-10"], ["2018-02-10", "2018-02-22"], ["2018-02-22", "2018-03-06"], ["2018-03-06", "2018-03-18"], ["2018-03-18", "2018-03-30"], ["2018-03-30", "2018-04-11"], ["2018-04-11", "2018-04-23"], ["2018-04-23", "2018-05-05"], ["2018-05-05", "2018-05-17"], ["2018-05-17", "2018-05-29"], ["2018-05-29", "2018-06-10"], ["2018-06-10", "2018-06-22"], ["2018-06-22", "2018-07-04"], ["2018-07-04", "2018-07-16"], ["2018-07-16", "2018-07-28"], ["2018-07-28", "2018-08-09"], ["2018-08-09", "2018-08-21"]]}
};

var chirps = ee.ImageCollection('UCSB-CHG/CHIRPS/DAILY').select('precipitation');
function aoiSum(aoi, d0, d1) {
  var col = chirps.filterDate(d0, d1);
  var v = ee.Algorithms.If(col.size().gt(0),
    col.sum().reduceRegion({reducer: ee.Reducer.mean(), geometry: aoi, scale: 5566}).get('precipitation'), 0);
  return ee.Number(ee.Algorithms.If(v, v, 0));
}
var feats = [];
Object.keys(EVENTS).forEach(function (name) {
  var e = EVENTS[name];
  var aoi = ee.Geometry.Rectangle(e.bbox);
  e.pairs.forEach(function (p, i) {
    var b = ee.Date(p[1]);
    feats.push(ee.Feature(null, {
      event: name, pair_index: i, pair: p[0] + '_' + p[1],
      total_mm: aoiSum(aoi, p[0], p[1]),
      tail3_mm: aoiSum(aoi, b.advance(-3, 'day'), b)
    }));
  });
});
var table = ee.FeatureCollection(feats);
print('rows (expect 131):', table.size());
print('first rows', table.limit(5));
Export.table.toDrive({collection: table, description: 'r1_chirps_pair_rain', folder: 'periyar',
  fileFormat: 'CSV', selectors: ['event', 'pair_index', 'pair', 'total_mm', 'tail3_mm']});

// Sikkim domain masks on the exact coherence grid (533 x 733, EPSG:4326) for the domain-restricted evaluation:
// slope (degrees, SRTM 30 m), JRC Global Surface Water occurrence and max_extent, and the distance (m) to the
// nearest JRC max_extent water pixel computed at 30 m before resampling.
var sik = ee.Geometry.Rectangle([88.35, 27.10, 88.75, 27.65]);
var slope = ee.Terrain.slope(ee.Image('USGS/SRTMGL1_003')).rename('slope_deg');
var gsw = ee.Image('JRC/GSW1_4/GlobalSurfaceWater');
var water = gsw.select('max_extent').unmask(0).eq(1);
var dist = water.fastDistanceTransform(512, 'pixels', 'squared_euclidean').sqrt()
  .multiply(ee.Image.pixelArea().sqrt()).rename('dist_water_m');
var stack = slope.addBands(gsw.select('occurrence').unmask(0).rename('jrc_occurrence'))
  .addBands(water.rename('jrc_max_extent')).addBands(dist).toFloat();
Map.centerObject(sik, 10);
Map.addLayer(slope, {min: 0, max: 60}, 'slope');
Map.addLayer(dist.lt(1000).selfMask(), {palette: ['blue']}, 'within 1 km of JRC water');
Export.image.toDrive({image: stack, description: 'r1_sikkim_domain_masks', folder: 'periyar', region: sik,
  crs: 'EPSG:4326', crsTransform: [0.0007504690431519806, 0, 88.35, 0, -0.0007503410641200507, 27.65],
  maxPixels: 1e9});
