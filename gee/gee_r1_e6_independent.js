// R1 E6 (rules fixed before any layer was compared): independent open flood/change layers on the study grids.
var K = {aoi: ee.Geometry.Rectangle([76.28, 10.00, 76.52, 10.22]),
         tr: [0.00075, 0, 76.28, 0, -0.22 / 293, 10.22], dim: '320x293'};
var S = {aoi: ee.Geometry.Rectangle([88.35, 27.10, 88.75, 27.65]),
         tr: [0.4 / 533, 0, 88.35, 0, -0.55 / 733, 27.65], dim: '533x733'};
var PROJ20 = ee.Projection('EPSG:4326').atScale(20);

// ---- Global Flood Database, Kerala 2018
var gfd = ee.ImageCollection('GLOBAL_FLOOD_DB/MODIS_EVENTS/V1').filterBounds(K.aoi)
  .filter(ee.Filter.and(ee.Filter.lte('began', '2018-08-31'), ee.Filter.gte('ended', '2018-08-08')));
print('GFD events intersecting the Kerala AOI, Aug 2018:', gfd.size(),
      gfd.aggregate_array('id'), gfd.aggregate_array('began'), gfd.aggregate_array('ended'),
      gfd.aggregate_array('dfo_main_cause'), gfd.aggregate_array('dfo_country'));
var gfdImg = gfd.select('flooded').max().and(gfd.select('jrc_perm_water').max().not()).unmask(0).rename('gfd_flood')
  .addBands(gfd.select('jrc_perm_water').max().unmask(0).rename('gfd_perm')).toByte();

// ---- Sentinel-2 with s2cloudless
function s2(aoi, start, end) {
  var l1c = ee.ImageCollection('COPERNICUS/S2_HARMONIZED').filterBounds(aoi).filterDate(start, end);
  var cp = ee.ImageCollection('COPERNICUS/S2_CLOUD_PROBABILITY').filterBounds(aoi).filterDate(start, end);
  var j = ee.Join.saveFirst('cp').apply(l1c, cp, ee.Filter.equals({leftField: 'system:index', rightField: 'system:index'}));
  return ee.ImageCollection(j).map(function (im) {
    im = ee.Image(im);
    var prob = ee.Image(im.get('cp')).select('probability');
    var mndwi = im.normalizedDifference(['B3', 'B11']).rename('mndwi');
    var ndvi = im.normalizedDifference(['B8', 'B4']).rename('ndvi');
    return mndwi.addBands(ndvi).addBands(prob.multiply(-1).rename('clear')).updateMask(prob.lt(40));
  });
}
function toGrid(img, g) {   // mean of 20 m sub-pixels onto the study grid
  return img.setDefaultProjection(PROJ20).reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 1024})
    .reproject({crs: 'EPSG:4326', crsTransform: g.tr});
}
function keralaS2(year, postStart, postEnd) {
  var pre = s2(K.aoi, year + '-01-01', year + '-03-31');
  var post = s2(K.aoi, postStart, postEnd);
  print('S2 scenes Kerala ' + year + ' pre/post:', pre.size(), post.size());
  var preW = pre.select('mndwi').median().gt(0);
  var postC = post.qualityMosaic('clear');              // clearest valid observation per pixel
  var valid = postC.select('mndwi').mask().and(preW.mask()).unmask(0);
  var flood = postC.select('mndwi').gt(0).and(preW.not()).unmask(0).multiply(valid);
  return toGrid(valid.toFloat().rename('valid_frac').addBands(flood.toFloat().rename('flood_frac')), K);
}
var k19 = keralaS2('2019', '2019-08-09', '2019-08-21');
var k18 = keralaS2('2018', '2018-08-15', '2018-08-26');

var sPre = s2(S.aoi, '2023-09-01', '2023-10-03'), sPost = s2(S.aoi, '2023-10-05', '2023-11-01');
print('S2 scenes Sikkim pre/post:', sPre.size(), sPost.size());
var mPre = sPre.median(), mPost = sPost.median();
var sValid = mPre.select('ndvi').mask().and(mPost.select('ndvi').mask()).unmask(0);
var sChange = mPre.select('ndvi').subtract(mPost.select('ndvi')).gt(0.2)
  .or(mPost.select('mndwi').gt(0).and(mPre.select('mndwi').lte(0))).unmask(0).multiply(sValid);
var sik = toGrid(sValid.toFloat().rename('valid_frac').addBands(sChange.toFloat().rename('change_frac')), S);

function ex(img, name, g) {
  Export.image.toDrive({image: img.clip(g.aoi), description: name, folder: 'periyar', fileNamePrefix: name,
    crs: 'EPSG:4326', crsTransform: g.tr, dimensions: g.dim, maxPixels: 1e9});
}
// GFD: no event intersects the AOI after 2016 (latest id 4378, 2016-07-07 to 08-03), so no export (run 24-Nov-2026)
ex(k18, 'r1_e6_k18_s2', K);
ex(k19, 'r1_e6_k19_s2', K);
ex(sik, 'r1_e6_sikkim_s2', S);
Map.centerObject(K.aoi, 11);
