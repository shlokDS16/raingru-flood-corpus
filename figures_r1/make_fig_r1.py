"""Figures of the revised article (RainGRU / Sentinel-1 coherence forecasting, five Indian events).

Adapted from the builders of the first version; every plotted number is read from the
same stored data as before (data/, outputs_*/metrics.json, outputs_maps_*/arrays.npz, transfer.json, rain CSVs).
Nothing is recomputed except the diagnostic check of the Sikkim stratum shares (check_shares).

Print rules: one font family (Arial), nothing below 8 pt at the stated print width, 600 dpi PNG.
Usage:  python make_fig_r1.py [fig1 fig2 fig3 fig4 fig34 fig6 fig7 fig8 fig9 fig10 fig11 fig91011 fig12 fig13 shares]
        (no argument = everything)
"""
import os, sys, glob, json, csv, math, datetime as dt
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import rasterio, geopandas as gpd, contextily as cx
from matplotlib.colors import ListedColormap, BoundaryNorm, TwoSlopeNorm
from matplotlib.patches import Patch, Rectangle
from matplotlib.lines import Line2D
from scipy import ndimage
from pyproj import Transformer
from shapely.geometry import box

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))                            # repository root
R = ROOT
D = os.path.join(R, 'data')
GEO = os.path.join(HERE, '_geo')
OUT = HERE
DPI = 600
FONT = 8.0                                                                    # minimum size at print width

plt.rcParams.update({'font.family': 'Arial', 'font.size': FONT, 'axes.labelsize': FONT, 'axes.titlesize': FONT,
                     'xtick.labelsize': FONT, 'ytick.labelsize': FONT, 'legend.fontsize': FONT, 'figure.dpi': 150,
                     'axes.linewidth': 0.7, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                     'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'savefig.facecolor': 'white'})
tf = Transformer.from_crs(4326, 3857, always_xy=True)
STROKE = [pe.withStroke(linewidth=1.8, foreground='black')]
COL = {'Kerala 2018': '#1f77b4', 'Kerala 2019': '#17becf', 'Hyderabad 2020': '#d62728', 'Assam 2020': '#2ca02c', 'Sikkim 2023': '#8a5ca8'}
# z-score colour scale: diverging purple (negative) to orange (positive), used only for z; the coherence panels are grey, the
# reference is red and the Otsu map blue, so no colour of the z scale is used for any other quantity in the same figure.
ZCMAP = 'PuOr_r'
ZNORM = lambda: TwoSlopeNorm(vmin=-3, vcenter=0, vmax=6)
# (name, coherence dir, flood reference raster, event dir used by the stored metrics, maps dir with arrays, rain csv, pairs)
EV = [dict(name='Kerala 2018', coh='coherence', ref='periyar2018_flood_ref_grid.tif', met='outputs_event1_rain', maps='outputs_maps_k18',
           rain='rain_event1_tail3.csv', geom='P165 DESC, S1A', kind='flood reference'),
      dict(name='Kerala 2019', coh='coherence_event2', ref='periyar2019_flood_ref.tif', met='outputs_event2_rain', maps='outputs_maps_k19',
           rain='rain_event2_tail3.csv', geom='P165 DESC, S1B', kind='flood reference'),
      dict(name='Hyderabad 2020', coh='coherence_hyd', ref='hyderabad2020_flood_ref.tif', met='outputs_hyd_rain', maps='outputs_maps_hyd',
           rain='rain_hyd_tail3.csv', geom='P165 DESC, S1A', kind='flood reference'),
      dict(name='Assam 2020', coh='coherence_assam', ref='assam2020_flood_ref.tif', met='outputs_assam_rain', maps='outputs_maps_assam',
           rain='rain_assam_tail3.csv', geom='P150 DESC, S1A', kind='flood reference'),
      dict(name='Sikkim 2023', coh='coherence_sikkim', ref='sikkim2023_change_ref.tif', met='outputs_sikkim_rain', maps='outputs_maps_sikkim',
           rain='rain_sikkim_tail3.csv', geom='P114 ASC, S1A', kind='surface-change reference')]
for e in EV:
    e['col'] = COL[e['name']]
LETTER = dict(zip([e['name'] for e in EV], 'abcde'))


# ------------------------------------------------------------------------------------------------ helpers
PAD = {'F01_corpus_locator.png': 0.10, 'F05_pipeline.png': 0.0}


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=DPI, bbox_inches='tight', pad_inches=PAD.get(name, 0.04))
    plt.close(fig)
    print('written', name)


def axi(fig, left, bottom, w, h, **kw):
    """Axes placed in inches from the lower-left corner of the figure."""
    W, H = fig.get_size_inches()
    return fig.add_axes([left / W, bottom / H, w / W, h / H], **kw)


def ref_bounds(e):
    with rasterio.open(os.path.join(D, e['ref'])) as ds:
        b = ds.bounds
        return b.left, b.bottom, b.right, b.top, ds.read(1) > 0


def pairs_of(cd):
    out = []
    for f in sorted(glob.glob(os.path.join(D, cd, '*.tif'))):
        b = os.path.basename(f).split('_')
        out.append((dt.datetime.strptime(b[1], '%Y%m%d'), dt.datetime.strptime(b[2], '%Y%m%d')))
    return out


def read_rain(f):
    rows = list(csv.reader(open(os.path.join(D, f))))[1:]
    return [r[0] for r in rows], np.array([float(r[1]) for r in rows])


def baseline_of(e):
    arrs = []
    for f in sorted(glob.glob(os.path.join(D, e['coh'], '*.tif')))[:-1]:       # pre-event pairs only
        with rasterio.open(f) as ds:
            arrs.append(np.nan_to_num(np.clip(ds.read(1).astype(np.float32), 0, 1)))
    return np.mean(np.stack(arrs), axis=0)


_riv = {}


def hydrorivers(W, S, E, N, max_ord=7):
    shp = os.path.join(GEO, 'hr', 'HydroRIVERS_v10_as_shp', 'HydroRIVERS_v10_as.shp')
    k = (W, S, E, N, max_ord)
    if k not in _riv:
        g = gpd.read_file(shp, bbox=(W, S, E, N))
        g = g[g.ORD_FLOW <= max_ord].to_crs(3857)
        _riv[k] = g
    return _riv[k]


def draw_rivers(ax, W, S, E, N, color='#7fd0ff', zorder=2.5, scale=0.6):
    g = hydrorivers(W, S, E, N)
    if len(g):
        lw = (1.7 - 0.2 * (g.ORD_FLOW.clip(2, 8) - 2)) * scale                 # larger rivers (small ORD_FLOW) are drawn thicker
        g.plot(ax=ax, color=color, linewidth=lw, zorder=zorder, alpha=0.95)
    return len(g)


def scalebar(ax, x0, y0, length, label, fs=FONT, color='k', halo=False, lw=3.0):
    ax.plot([x0, x0 + length], [y0, y0], color='k', lw=lw, zorder=7, solid_capstyle='butt')
    ax.plot([x0, x0 + length], [y0, y0], color='w', lw=lw * 0.4, zorder=8, solid_capstyle='butt')
    ax.text(x0 + 0.5 * length, y0, label, fontsize=fs, ha='center', va='bottom', color=color, zorder=9,
            path_effects=STROKE if halo else [pe.withStroke(linewidth=1.5, foreground='white')])


def north(ax, nx, ny0, ny1, color='k', halo=False, fs=FONT):
    ax.annotate('N', xy=(nx, ny1), xytext=(nx, ny0), fontsize=fs, ha='center', va='center', fontweight='bold', color=color, zorder=9,
                path_effects=STROKE if halo else None, arrowprops=dict(arrowstyle='-|>', color=color, lw=1.1))


def corner_ticks(ax, x0, x1, y0, y1, W, S, E, N, fs=FONT):
    ax.set_xticks([x0, x1]); ax.set_xticklabels([f'{W:.2f}°E', f'{E:.2f}°E'], fontsize=fs)
    for lab, ha in zip(ax.get_xticklabels(), ['left', 'right']):
        lab.set_ha(ha)
    ax.set_yticks([y0, y1]); ax.set_yticklabels([f'{S:.2f}°N', f'{N:.2f}°N'], fontsize=fs, rotation=90)
    for lab, va in zip(ax.get_yticklabels(), ['bottom', 'top']):
        lab.set_va(va)
    ax.tick_params(length=2, pad=1)


def merc_map(ax, e, source, zoom=None, towns=None, km=None, halo=True, ticks=True, ref_fill=True, rivers=True, ref_edge=False):
    """Satellite or relief basemap in Web Mercator, reference overlay, rivers, towns, scale bar, north arrow."""
    W, S, E, N, ref = ref_bounds(e)
    z = zoom or (12 if (E - W) < 0.45 else 11)
    img, ext = cx.bounds2img(W, S, E, N, ll=True, zoom=z, source=source)
    ax.imshow(img, extent=ext, interpolation='bilinear')
    x0, y0 = tf.transform(W, S); x1, y1 = tf.transform(E, N)
    if ref_fill:
        ov = np.zeros(ref.shape + (4,)); ov[ref] = (1.0, 0.15, 0.15, 0.85)
        ax.imshow(ov, extent=(x0, x1, y0, y1), interpolation='nearest', zorder=3)
    nr = draw_rivers(ax, W, S, E, N) if rivers else 0
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
    if ticks:
        corner_ticks(ax, x0, x1, y0, y1, W, S, E, N)
    else:
        ax.set_xticks([]); ax.set_yticks([])
    for nm, lo, la, dx, dy in (towns or []):
        px, py = tf.transform(lo, la)
        ax.plot(px, py, 'o', ms=3, mfc='white', mec='k', mew=0.6, zorder=5)
        ax.annotate(nm, (px, py), xytext=(dx, dy), textcoords='offset points', fontsize=FONT, color='white', zorder=6, path_effects=STROKE,
                    ha='left' if dx >= 0 else 'right')
    km = km or (10 if (E - W) > 0.5 else 5)
    latc = 0.5 * (S + N); deg = km / (111.32 * math.cos(math.radians(latc)))
    sx0, sy0 = tf.transform(W + 0.05 * (E - W), S + 0.06 * (N - S)); sx1, _ = tf.transform(W + 0.05 * (E - W) + deg, S + 0.06 * (N - S))
    scalebar(ax, sx0, sy0, sx1 - sx0, f'{km} km', color='white', halo=True)
    nx, ny = tf.transform(E - 0.07 * (E - W), N - 0.20 * (N - S)); _, ny2 = tf.transform(E - 0.07 * (E - W), N - 0.06 * (N - S))
    north(ax, nx, ny, ny2, color='white', halo=True)
    return W, S, E, N, ref, nr


def deg_map_furniture(ax, W, S, E, N, km=None, ticks=True, fs=FONT):
    """Plain degree axes for the grey/z-score maps (no basemap)."""
    ax.set_xlim(W, E); ax.set_ylim(S, N)
    ax.set_aspect(1 / math.cos(math.radians(0.5 * (S + N))))
    if ticks:
        corner_ticks(ax, W, E, S, N, W, S, E, N, fs)
    else:
        ax.set_xticks([]); ax.set_yticks([])
    km = km or (10 if (E - W) > 0.5 else 5)
    deg = km / (111.32 * math.cos(math.radians(0.5 * (S + N))))
    sx0 = W + 0.05 * (E - W); sy0 = S + 0.07 * (N - S)
    scalebar(ax, sx0, sy0, deg, f'{km} km')


TOWNS = {'Kerala 2018': [('Aluva', 76.353, 10.108, 3, -9), ('Kalady', 76.442, 10.167, 3, 3)],
         'Kerala 2019': [('Aluva', 76.353, 10.108, 3, -9), ('Kalady', 76.442, 10.167, 3, 3)],
         'Hyderabad 2020': [('Hussain Sagar', 78.473, 17.424, 3, 3), ('Himayat Sagar', 78.395, 17.335, 3, 3)],
         'Assam 2020': [('Barpeta', 91.006, 26.322, 3, 3), ('Brahmaputra', 91.35, 26.30, 3, 4)],
         'Sikkim 2023': [('Chungthang', 88.643, 27.605, -3, 3), ('Mangan', 88.532, 27.508, 3, 2), ('Singtam', 88.527, 27.235, 3, 2),
                         ('Rangpo', 88.531, 27.176, 3, -9)]}


# ------------------------------------------------------------------------------------------------ Figure 1
def fig1():
    """India locator on shaded relief; Kerala 2018 and Kerala 2019 drawn as two separate markers and labels."""
    Wd, Sd, Ed, Nd = 65.5, 5.0, 98.5, 37.0
    img, ext = cx.bounds2img(Wd, Sd, Ed, Nd, ll=True, zoom=6, source=cx.providers.Esri.WorldShadedRelief)
    x0, y0 = tf.transform(Wd, Sd); x1, y1 = tf.transform(Ed, Nd)
    fw = 3.5
    mh = fw * (y1 - y0) / (x1 - x0)
    keyh = 1.2
    fig = plt.figure(figsize=(fw, mh + keyh))
    ax = axi(fig, 0.0, keyh, fw, mh)
    ax.imshow(img, extent=ext, interpolation='bilinear', alpha=0.95)
    coast = gpd.read_file(os.path.join(GEO, 'ne_10m_coastline', 'ne_10m_coastline.shp')).to_crs(3857)
    riv = gpd.read_file(os.path.join(GEO, 'ne_10m_rivers_lake_centerlines', 'ne_10m_rivers_lake_centerlines.shp'))
    riv = riv[riv.geometry.intersects(box(Wd, Sd, Ed, Nd))].to_crs(3857)
    coast.plot(ax=ax, color='#333333', linewidth=0.4)
    riv.plot(ax=ax, color='#2b6cb0', linewidth=0.4, alpha=0.8)
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
    ax.set_xticks([]); ax.set_yticks([])
    # event table: letter, centre (lon, lat), label anchor (lon, lat), ring size, key text
    items = [('a', 'Kerala 2018', (76.40, 10.11), (70.2, 12.9), 11, 'P165 DESC, 37 pairs, co-event 2018-08-21'),
             ('b', 'Kerala 2019', (76.40, 10.11), (70.2, 8.4), 6, 'P165 DESC, 13 pairs, co-event 2019-08-10'),
             ('c', 'Hyderabad 2020', (78.50, 17.375), (85.8, 14.2), 9, 'P165 DESC, 13 pairs, co-event 2020-10-21'),
             ('d', 'Assam 2020', (91.30, 26.40), (93.6, 21.8), 9, 'P150 DESC, 27 pairs, co-event 2020-07-15'),
             ('e', 'Sikkim 2023', (88.55, 27.375), (81.2, 31.6), 9, 'P114 ASC, 54 pairs, co-event 2023-10-14')]
    for let, name, (lo, la), (lx, ly), ms, _ in items:
        col = COL[name]
        px, py = tf.transform(lo, la); tx, ty = tf.transform(lx, ly)
        ax.plot(px, py, 'o', ms=ms, mfc='none', mec=col, mew=1.6, zorder=6)
        ax.annotate(f'({let}) {name}', xy=(px, py), xytext=(tx, ty), fontsize=FONT, ha='center', va='center', zorder=7,
                    bbox=dict(boxstyle='round,pad=0.25', fc='white', ec=col, lw=1.0, alpha=0.96),
                    arrowprops=dict(arrowstyle='-', color=col, lw=0.9, shrinkA=0, shrinkB=ms * 0.55))
    # graticule labels only on the edges
    for lon in (70, 80, 90):
        gx, gy = tf.transform(lon, Sd)
        ax.plot([tf.transform(lon, la)[0] for la in np.linspace(Sd, Nd, 20)], [tf.transform(lon, la)[1] for la in np.linspace(Sd, Nd, 20)],
                color='k', lw=0.3, alpha=0.35, ls=':')
        ax.text(gx, gy + (y1 - y0) * 0.008, f'{lon}°E', fontsize=FONT, ha='center', va='bottom', zorder=8,
                path_effects=[pe.withStroke(linewidth=1.8, foreground='white')])
    for lat in (10, 20, 30):
        gx, gy = tf.transform(Wd, lat)
        ax.plot([tf.transform(lo, lat)[0] for lo in np.linspace(Wd, Ed, 20)], [tf.transform(lo, lat)[1] for lo in np.linspace(Wd, Ed, 20)],
                color='k', lw=0.3, alpha=0.35, ls=':')
        ax.text(gx + (x1 - x0) * 0.008, gy, f'{lat}°N', fontsize=FONT, ha='left', va='bottom', zorder=8,
                path_effects=[pe.withStroke(linewidth=1.8, foreground='white')])
    lat_s = 7.2; km = 500; deg = km / (111.32 * math.cos(math.radians(lat_s)))
    sx0, sy0 = tf.transform(86.0, lat_s); sx1, _ = tf.transform(86.0 + deg, lat_s)
    scalebar(ax, sx0, sy0, sx1 - sx0, f'{km} km')
    nx, ny = tf.transform(96.2, 33.3); _, ny2 = tf.transform(96.2, 35.4)
    north(ax, nx, ny, ny2)
    for s in ax.spines.values():
        s.set_linewidth(0.8)
    # key (replaces the long labels of the original figure)
    kx = fig.add_axes([0, 0, 1, keyh / fig.get_size_inches()[1]]); kx.axis('off'); kx.set_xlim(0, 1); kx.set_ylim(0, 1)
    nlin = len(items) + 1
    for i, (let, name, _, _, _, txt) in enumerate(items):
        yy = 1 - (i + 0.8) / nlin
        kx.add_patch(Rectangle((0.035, yy - 0.05), 0.022, 0.10, fc='none', ec=COL[name], lw=1.4, transform=kx.transAxes))
        kx.text(0.075, yy, f'({let}) {name}: {txt}', fontsize=FONT, va='center', ha='left', transform=kx.transAxes)
    kx.text(0.035, 1 - (len(items) + 0.8) / nlin, 'Relief: Esri; coastline, rivers: Natural Earth',
            fontsize=FONT, va='center', ha='left', color='#333333', transform=kx.transAxes)
    save(fig, 'F01_corpus_locator.png')


# ------------------------------------------------------------------------------------------------ Figure 2
def fig2():
    """Five AOI cards on imagery, rivers (HydroRIVERS) in every panel, fonts >= 8 pt at 6.3 in."""
    fw, fh = 6.3, 5.45
    fig = plt.figure(figsize=(fw, fh))
    boxes = [(0.42, 3.05, 1.9, 1.9), (2.62, 3.05, 1.9, 1.9), (0.42, 0.45, 1.9, 1.75), (2.62, 0.45, 1.9, 1.75), (4.78, 0.45, 1.4, 4.5)]
    counts = {}
    for e, (l, b, w, h) in zip(EV, boxes):
        ax = axi(fig, l, b, w, h)
        W, S, E, N, ref, nr = merc_map(ax, e, cx.providers.Esri.WorldImagery, towns=TOWNS[e['name']])
        counts[e['name']] = nr
        sub = f"{e['kind'].replace('surface-change reference','change reference')}, {dt.datetime.strptime(pairs_of(e['coh'])[-1][1].strftime('%Y%m%d'), '%Y%m%d'):%Y-%m-%d}"
        ax.set_title(f"({LETTER[e['name']]}) {e['name']}\n{sub}\n{100 * ref.mean():.2f}% of grid pixels", fontsize=FONT, loc='left', pad=3)
        ax.set_anchor('NW')
    fig.legend(handles=[Patch(fc=(1, 0.15, 0.15, 0.85), label='reference flood or surface-change pixels'),
                        Line2D([0], [0], color='#7fd0ff', lw=1.4, label='rivers (HydroRIVERS)')],
               loc='lower center', ncol=2, frameon=True, bbox_to_anchor=(0.5, 0.015))
    fig.text(0.99, 0.03, 'Basemap: Esri', fontsize=FONT, ha='right', color='#333333')
    print('river segments per panel:', counts)
    save(fig, 'F02_aoi_cards.png')


# ------------------------------------------------------------------------------------------------ Figures 3, 4 and the merge
def fig3():
    """Archive timelines on a common axis. The box listing Chennai 2023 and Krishna 2019 is removed."""
    fig = plt.figure(figsize=(6.3, 3.9))
    ax = axi(fig, 1.62, 0.62, 3.4, 3.05)
    n = len(EV); rows = []
    for i, e in enumerate(EV):
        pr = pairs_of(e['coh']); y = n - i; t0 = pr[0][0]
        for a, b in pr[:-1]:
            ax.plot([(a - t0).days, (b - t0).days], [y, y], color=e['col'], lw=7, solid_capstyle='butt', alpha=0.85)
        a, b = pr[-1]
        ax.plot([(a - t0).days, (b - t0).days], [y, y], color='k', lw=7, solid_capstyle='butt')
        span = (b - t0).days
        ax.text(span + 14, y, f'{len(pr)} pairs, {span} days\nco-event {b:%Y-%m-%d}', fontsize=FONT, va='center', ha='left', bbox=dict(fc='white', ec='none', pad=1.5), zorder=5)
        ax.text(-14, y, f"{e['name']}\n{e['geom']}\nfrom {t0:%Y-%m-%d}", fontsize=FONT, va='center', ha='right', color=e['col'])
        rows.append((e['name'], len(pr), span))
    ax.axvline(365, color='#2f5d2f', lw=0.9, ls='--')
    ax.text(365, n + 0.62, 'one year', fontsize=FONT, color='#2f5d2f', ha='center', va='bottom')
    ax.set_xlim(-8, 700); ax.set_ylim(0.45, n + 0.55)
    ax.set_yticks([]); ax.set_xticks(range(0, 701, 100))
    ax.set_xlabel('days since the first pair of the archive (each bar is one 12-day pair; black is the co-event pair)')
    for s in ['top', 'right', 'left']:
        ax.spines[s].set_visible(False)
    save(fig, 'F03_archives.png')
    print('F03 rows', rows)


def fig4():
    """Three-day antecedent rain per pair (CHIRPS scene mean), 8 pt fonts."""
    fig, axes = plt.subplots(5, 1, figsize=(6.3, 7.4))
    for ax, e in zip(axes, EV):
        pairs, r = read_rain(e['rain']); t = np.arange(1, len(r) + 1)
        ax.bar(t[:-1], r[:-1], color='#b8c4d6', width=0.8, label='pre-event pairs')
        ax.bar(t[-1], r[-1], color=e['col'], width=0.8, label='co-event pair')
        mx = r[:-1].max(); ax.axhline(mx, color='k', lw=0.8, ls='--')
        ax.text(0.7, mx, f'largest pre-event value: {mx:.1f} mm', fontsize=FONT, va='top' if e['name'] == 'Kerala 2019' else 'bottom', ha='left')
        tag = (f"{e['name']}: co-event 0.0 mm (dry acquisition)" if r[-1] <= 0 else
               f"{e['name']}: co-event {r[-1]:.1f} mm, {r[-1] / mx:.2f} times the largest pre-event value")
        ax.text(0.99, 0.96, tag, transform=ax.transAxes, fontsize=FONT, ha='right', va='top', bbox=dict(fc='white', ec=e['col'], lw=0.8))
        if e['name'] == 'Kerala 2019':
            ax.axhline(144.6, color='#1f77b4', lw=0.8, ls='-.')
            ax.text(0.7, 144.6, 'Kerala 2018 archive maximum: 144.6 mm', fontsize=FONT, va='bottom', ha='left', color='#1f77b4')
        ax.set_ylabel('3-day rain (mm)')
        ax.set_xlim(0.3, len(r) + 0.7); ax.set_ylim(0, max(r.max() * 1.45, 5))
        lab = [pairs[0].split('_')[0], pairs[len(pairs) // 2].split('_')[0], pairs[-1].split('_')[1]]
        ax.set_xticks([1, len(r) // 2 + 1, len(r)]); ax.set_xticklabels(lab)
        for s in ['top', 'right']:
            ax.spines[s].set_visible(False)
    axes[-1].set_xlabel('12-day pair (labelled by acquisition date)')
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(h_pad=0.9, rect=(0, 0.03, 1, 1))
    save(fig, 'F04_rain.png')


def fig34():
    """S5 candidate: archive timeline and rain series of each event share one time axis (days since the first pair)."""
    fw = 6.3
    rowh, strip, gap, head = 0.74, 0.14, 0.05, 0.32
    pitch = head + strip + gap + rowh + 0.20
    top, bot = 0.10, 0.95
    fh = top + pitch * 5 + bot
    fig = plt.figure(figsize=(fw, fh))
    xl, aw = 0.62, 5.45
    xmax = 700
    last = None
    for i, e in enumerate(EV):
        pr = pairs_of(e['coh']); t0 = pr[0][0]
        pairs, r = read_rain(e['rain'])
        ytop = fh - top - i * pitch
        yst = ytop - head - strip
        yrain = yst - gap - rowh
        axs = axi(fig, xl, yst, aw, strip); axr = axi(fig, xl, yrain, aw, rowh, sharex=axs)
        starts = np.array([(a - t0).days for a, b in pr]); span = (pr[-1][1] - t0).days
        for k, (a, b) in enumerate(pr):
            c = 'k' if k == len(pr) - 1 else e['col']
            axs.plot([starts[k], starts[k] + 12], [0, 0], color=c, lw=9, solid_capstyle='butt', alpha=0.85 if k < len(pr) - 1 else 1)
        axs.set_ylim(-1, 1); axs.axis('off')
        mx = r[:-1].max()
        axr.bar(starts[:-1] + 6, r[:-1], width=10.5, color='#b8c4d6')
        axr.bar(starts[-1] + 6, r[-1], width=10.5, color=e['col'])
        axr.axhline(mx, color='k', lw=0.8, ls='--')
        k19 = e['name'] == 'Kerala 2019'
        axr.text(375 if k19 else 2, mx - (14 if k19 else 0), f'largest pre-event value {mx:.1f} mm', fontsize=FONT, va='top' if k19 else 'bottom', ha='left')
        if e['name'] == 'Kerala 2019':
            axr.axhline(144.6, color='#1f77b4', lw=0.8, ls='-.')
            axr.text(375, 144.6 + 8, 'Kerala 2018 archive maximum 144.6 mm', fontsize=FONT, va='bottom', ha='left', color='#1f77b4')
        axr.axvline(365, color='#2f5d2f', lw=0.8, ls='--', zorder=0)
        axr.set_xlim(-8, xmax); axr.set_ylim(0, max(r.max(), 144.6 if e['name'] == 'Kerala 2019' else 0) * 1.32)
        axr.set_ylabel('3-day rain (mm)')
        for s in ['top', 'right']:
            axr.spines[s].set_visible(False)
        if i < 4:
            axr.set_xticklabels([])
        co = (f'co-event {r[-1]:.1f} mm' + (f', {r[-1] / mx:.2f} times the largest pre-event value' if r[-1] > 0 else ' (dry acquisition)'))
        fig.text(xl / fw, (ytop - 0.02) / fh, f"{e['name']}  ({e['geom']}; from {t0:%Y-%m-%d})", fontsize=FONT, fontweight='bold', color=e['col'], va='top', ha='left')
        fig.text(xl / fw, (ytop - 0.16) / fh, f"{len(pr)} pairs, {span} days; co-event {pr[-1][1]:%Y-%m-%d}; {co}", fontsize=FONT, va='top', ha='left')
        last = axr
    last.set_xticks(range(0, 701, 100))
    last.set_xlabel('days since the first pair of the archive (12-day pairs; one year is marked by the green dashed line)')
    fig.legend(handles=[Patch(fc='#b8c4d6', label='pre-event pair'), Patch(fc='#777777', label='co-event pair (event colour in the rain bars, black in the archive strip)'),
                        Line2D([0], [0], color='k', ls='--', lw=0.8, label='largest pre-event value'),
                        Line2D([0], [0], color='#2f5d2f', ls='--', lw=0.8, label='one year')],
               loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0))
    save(fig, 'F03_04_merged_archive_rain.png')


# ------------------------------------------------------------------------------------------------ Figure 6 and 8
def fig6():
    """z-score gallery; z on a diverging purple-orange scale, distinct from grey coherence and red/blue reference-map colours."""
    fw = 6.3
    cw, gapx = 1.40, 0.12
    left = 0.42
    heads = 0.52
    rows = []
    for e in EV:
        W, S, E, N, _ = ref_bounds(e)
        asp = (N - S) / (E - W) / math.cos(math.radians(0.5 * (S + N)))
        rows.append(min(asp, 1.0) * cw)
    rowgap = 0.30
    foot = 0.66
    fh = heads + sum(rows) + rowgap * 5 + foot
    fig = plt.figure(figsize=(fw, fh))
    norm = ZNORM(); y = fh - heads
    im = None
    heads_txt = ['co-event coherence', 'BiGRU-A z-score', 'reference (red) and Otsu map (blue)']
    for ri, (e, rh) in enumerate(zip(EV, rows)):
        a = np.load(os.path.join(R, e['maps'], 'arrays.npz')); m = json.load(open(os.path.join(R, e['maps'], 'metrics.json')))
        W, S, E, N, _ = ref_bounds(e); ext = (W, E, S, N)
        y -= rh
        axs = [axi(fig, left + k * (cw + gapx), y, cw, rh) for k in range(3)]
        for ax in axs:
            ax.set_anchor('NW')
        lo, hi = np.percentile(a['co_coh'], [2, 98])
        axs[0].imshow(a['co_coh'], cmap='gray', vmin=lo, vmax=hi, extent=ext, interpolation='nearest')
        deg_map_furniture(axs[0], W, S, E, N, ticks=True)
        im = axs[1].imshow(a['z_enh'], cmap=ZCMAP, norm=norm, extent=ext, interpolation='nearest')
        deg_map_furniture(axs[1], W, S, E, N, ticks=False)
        axs[1].set_xlabel(f"within-event AUC {m['metrics']['EnhancedGRU']['auc']:.3f}", labelpad=2)
        axs[2].imshow(np.full(a['ref'].shape + (3,), 0.93), extent=ext, interpolation='nearest')
        ov = np.zeros(a['ref'].shape + (4,)); ov[a['mask_enh'].astype(bool)] = (0.10, 0.35, 0.85, 0.85)
        axs[2].imshow(ov, extent=ext, interpolation='nearest', zorder=2)
        ov2 = np.zeros(a['ref'].shape + (4,)); ov2[a['ref'].astype(bool)] = (0.90, 0.15, 0.15, 0.75)
        axs[2].imshow(ov2, extent=ext, interpolation='nearest', zorder=3)
        deg_map_furniture(axs[2], W, S, E, N, ticks=False)
        fig.text(0.04 / fw, (y + rh / 2) / fh, e['name'], rotation=90, fontsize=FONT, fontweight='bold', color=e['col'], ha='left', va='center')
        if ri == 0:
            for ax, t in zip(axs, heads_txt):
                ax.set_title(t, fontsize=FONT, loc='left', pad=3)
        y -= rowgap
    cax = axi(fig, left + 3 * (cw + gapx) + 0.02, fh - heads - 2.8, 0.14, 2.1)
    cb = fig.colorbar(im, cax=cax); cb.set_label('damage z-score (z = (forecast - observed) / sd)', fontsize=FONT); cb.ax.tick_params(labelsize=FONT)
    cb.set_ticks([-3, 0, 3, 6])
    fig.legend(handles=[Patch(fc=(0.90, 0.15, 0.15, 0.75), label='reference flood or surface-change pixels'),
                        Patch(fc=(0.10, 0.35, 0.85, 0.85), label='damage-proxy map at the Otsu operating point'),
                        Patch(fc='#808080', label='co-event coherence (grey, brighter is more coherent)')],
               loc='lower center', ncol=1, frameon=False, bbox_to_anchor=(0.45, 0.005))
    save(fig, 'F06_zscore_gallery.png')


def fig8():
    """Kerala 2018 to Kerala 2019 transfer maps; same z colour scale as Figure 6."""
    tu = np.load(os.path.join(R, 'outputs_maps_transfer_uncond', 'arrays_A_to_B.npz')); tc = np.load(os.path.join(R, 'outputs_maps_transfer_rain', 'arrays_A_to_B.npz'))
    ju = json.load(open(os.path.join(R, 'outputs_maps_transfer_uncond', 'transfer.json'))); jc = json.load(open(os.path.join(R, 'outputs_maps_transfer_rain', 'transfer.json')))
    e = EV[1]
    fw, fh = 6.3, 2.95
    fig = plt.figure(figsize=(fw, fh))
    cw = 1.62; x = [0.42, 0.42 + cw + 0.18, 0.42 + 2 * (cw + 0.18)]
    W, S, E, N, ref = ref_bounds(e)
    ch = cw * (tf.transform(E, N)[1] - tf.transform(W, S)[1]) / (tf.transform(E, N)[0] - tf.transform(W, S)[0])
    axs = [axi(fig, xx, 0.55, cw, ch) for xx in x]
    merc_map(axs[0], e, cx.providers.Esri.WorldImagery, zoom=12, towns=None, km=5)
    x0, y0 = tf.transform(W, S); x1, y1 = tf.transform(E, N); mext = (x0, x1, y0, y1)
    axs[0].set_title('(a) Kerala 2019 flood reference\n2019-08-10', fontsize=FONT, loc='left', pad=3)
    norm = ZNORM(); im = None
    for ax, arr, j, ttl in [(axs[1], tu['z'], ju['A_to_B'], '(b) unconditioned transfer'), (axs[2], tc['z'], jc['A_to_B'], '(c) rain-conditioned transfer')]:
        im = ax.imshow(arr, cmap=ZCMAP, norm=norm, extent=mext, interpolation='nearest')
        edge = ref & ~ndimage.binary_erosion(ref)
        ov = np.zeros(ref.shape + (4,)); ov[edge] = (0, 0, 0, 0.9)
        ax.imshow(ov, extent=mext, interpolation='nearest', zorder=3)
        ax.set_title(f'{ttl}\nAUC {j["auc"]:.3f}, PR-AUC {j["pr_auc"]:.3f}', fontsize=FONT, loc='left', pad=3)
        ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
        corner_ticks(ax, x0, x1, y0, y1, W, S, E, N)
        deg = 5 / (111.32 * math.cos(math.radians(0.5 * (S + N))))
        sx0, sy0 = tf.transform(W + 0.05 * (E - W), S + 0.06 * (N - S)); sx1, _ = tf.transform(W + 0.05 * (E - W) + deg, S + 0.06 * (N - S))
        scalebar(ax, sx0, sy0, sx1 - sx0, '5 km')
        nx, ny = tf.transform(E - 0.07 * (E - W), N - 0.20 * (N - S)); _, ny2 = tf.transform(E - 0.07 * (E - W), N - 0.06 * (N - S))
        north(ax, nx, ny, ny2)
    for ax in axs:
        ax.set_aspect('auto')
    cax = axi(fig, x[2] + cw + 0.12, 0.55 + 0.2, 0.13, ch - 0.4)
    cb = fig.colorbar(im, cax=cax); cb.set_label('damage z-score', fontsize=FONT); cb.ax.tick_params(labelsize=FONT); cb.set_ticks([-3, 0, 3, 6])
    fig.text(0.42 / fw, 0.07 / fh, 'Black outline in (b) and (c): the reference of (a). Basemap: Esri World Imagery.', fontsize=FONT, color='#333333')
    save(fig, 'F08_rescue_maps.png')


# ------------------------------------------------------------------------------------------------ Figure 7 and 12
def fig7():
    def tj(d):
        return json.load(open(os.path.join(R, d, 'transfer.json')))
    pairs = [('Kerala 2019', tj('outputs_transfer_uncond_local'), tj('outputs_transfer_rain')),
             ('Sikkim 2023', tj('outputs_transfer_sikkim_uncond'), tj('outputs_transfer_sikkim')),
             ('Hyderabad 2020', tj('outputs_transfer_hyd_uncond'), tj('outputs_transfer_hyd')),
             ('Assam 2020', tj('outputs_transfer_assam_uncond'), tj('outputs_transfer_assam'))]
    rows, U, C = [], [], []
    for nm, u, c in pairs:
        rows += [f'Kerala 2018 → {nm}', f'{nm} → Kerala 2018']
        U += [u['A_to_B']['auc'], u['B_to_A']['auc']]; C += [c['A_to_B']['auc'], c['B_to_A']['auc']]
    U, C = np.array(U), np.array(C); Dl = C - U
    fig, ax = plt.subplots(figsize=(6.3, 3.55))
    M = np.column_stack([U, C])
    im = ax.imshow(M, cmap='YlGnBu', vmin=0.45, vmax=0.75, aspect='auto')
    for i in range(len(rows)):
        for j in range(2):
            ax.text(j, i, f'{M[i, j]:.3f}', ha='center', va='center', color='white' if M[i, j] > 0.64 else 'black')
        dcol = '#1a7f37' if Dl[i] > 0.02 else ('#b91c1c' if Dl[i] < -0.02 else '#555555')
        ax.text(2.0, i, f'{Dl[i]:+.3f}', ha='center', va='center', color=dcol, fontweight='bold')
    ax.axvline(1.5, color='k', lw=0.6)
    ax.set_xlim(-0.5, 2.5); ax.set_xticks([0, 1, 2]); ax.set_xticklabels(['unconditioned\n(BiGRU-A)', 'rain-conditioned\n(RainGRU)', 'Δ AUC'])
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows)
    ax.add_patch(plt.Rectangle((-0.5, -0.5), 3, 1, fill=False, ec='#8a5ca8', lw=1.8))
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.10); cb.set_label('ROC-AUC on the test event'); cb.ax.tick_params(labelsize=FONT)
    ax.set_title('Cross-event transfer, ensemble of five, paired runs under one configuration', loc='left')
    fig.tight_layout()
    save(fig, 'F07_transfer_heatmap.png')
    print('F07 uncond', np.round(U, 3), 'cond', np.round(C, 3))


E1_JSON = os.path.join(HERE, '..', 'experiments', 'logs', 'e1_analysis.json')
E1_KEY = {'Kerala 2018': 'k18', 'Kerala 2019': 'k19', 'Hyderabad 2020': 'hyd', 'Assam 2020': 'assam', 'Sikkim 2023': 'sikkim'}


def fig12():
    """Within-event skill against archive length from the R1-E1 ten-seed means (95% t CI of the mean as bars).
    Reads experiments/logs/e1_analysis.json (final run only: stops if the run is marked incomplete)."""
    d = json.load(open(E1_JSON))
    if not d.get('complete'):
        raise SystemExit('e1_analysis.json is provisional; run analyse_e1.py without --allow-partial first')
    pts = []
    for e in EV:
        x = d['events'][E1_KEY[e['name']]]
        ne = len(pairs_of(e['coh']))
        b, r = x['models']['BiGRU-A']['auc'], x['models']['RainGRU']['auc']
        pts.append((e['name'], ne, b['mean'], b['ci95'][0], b['ci95'][1], x['ccd']['auc'], r['mean'], r['ci95'][0], r['ci95'][1], e['col'], b['n']))
    fig, ax = plt.subplots(figsize=(6.3, 3.9))
    ax.axhline(0.5, color='k', lw=0.7, ls=':'); ax.text(59, 0.503, 'chance', ha='right')
    for name, ne, bm, blo, bhi, ccd, rm, rlo, rhi, col, n in pts:
        ax.errorbar(ne, bm, yerr=[[bm - blo], [bhi - bm]], fmt='o', color=col, ms=7, capsize=3, lw=1.2, zorder=4)
        ax.errorbar(ne + 0.9, rm, yerr=[[rm - rlo], [rhi - rm]], fmt='^', color=col, ms=6, mfc='none', mew=1.2, capsize=2, lw=0.9, zorder=3)
        ax.plot(ne - 0.9, ccd, 's', color=col, ms=5, mfc='none', mew=1.2, zorder=3)
        dx, dy = 1.8, 0.012
        if name == 'Kerala 2019':
            dy = -0.035
        ax.annotate(name, (ne, bm), xytext=(ne + dx, bm + dy), color=col)
    E4_JSON = os.path.join(HERE, '..', 'experiments', 'logs', 'e4_analysis.json')
    if os.path.exists(E4_JSON):
        from scipy import stats as _st
        d4 = json.load(open(E4_JSON))
        if not d4.get('complete'):
            raise SystemExit('e4_analysis.json is provisional')
        col_of = {e['name']: e['col'] for e in EV}
        for ekey, nm in (('k18', 'Kerala 2018'), ('assam', 'Assam 2020'), ('sikkim', 'Sikkim 2023')):
            ps = d4['events'][ekey]['models']['BiGRU-A']['per_seed_auc']
            seeds = sorted(ps['full'].keys())
            series = {'d12': [np.mean([ps[c][sd] for c in ('d12_e0', 'd12_e6', 'd12_e12')]) for sd in seeds], 'd19': [ps['d19_e0'][sd] for sd in seeds]}
            for key, xx in (('d12', 13), ('d19', 20)):
                v = np.array(series[key]); m_ = v.mean(); h = _st.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
                ax.errorbar(xx, m_, yerr=h, fmt='D', color=col_of[nm], ms=5.5, mfc='white', mew=1.3, capsize=2.5, lw=1.0, zorder=5)
                print('F12 E4', nm, key, round(m_, 3), '+-', round(h, 3))
    ax.legend(handles=[Line2D([0], [0], marker='D', color='k', ls='', ms=5, mfc='white', label='BiGRU-A trained on a truncated archive, mean of 5 seeds'), Line2D([0], [0], marker='o', color='k', ls='', ms=6, label='BiGRU-A, mean of 10 seeds (bar: 95% CI)'),
                       Line2D([0], [0], marker='^', color='k', ls='', ms=6, mfc='none', label='RainGRU, mean of 10 seeds (bar: 95% CI)'),
                       Line2D([0], [0], marker='s', color='k', ls='', ms=5, mfc='none', label='CCD (deterministic)')], loc='upper left', frameon=False)
    ax.set_xlabel('pre-event archive length (12-day coherence pairs)'); ax.set_ylabel('within-event ROC-AUC')
    ax.set_xlim(8, 60); ax.set_ylim(0.38, 0.76)
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    save(fig, 'F12_depth.png')
    for p in pts:
        print('F12', p[0], 'pairs', p[1], 'BiGRU-A', round(p[2], 3), [round(p[3], 3), round(p[4], 3)], 'CCD', round(p[5], 3),
              'RainGRU', round(p[6], 3), [round(p[7], 3), round(p[8], 3)], 'n', p[10])


# ------------------------------------------------------------------------------------------------ Figures 9, 10, 11 (separate) and the merge
STRATA_CMAP = ListedColormap(['#e8a48f', '#f2d27a', '#8fc98f']); STRATA_NORM = BoundaryNorm([0, 0.45, 0.60, 1.0001], 3)


def draw_envelope(ax, e):
    m = json.load(open(os.path.join(R, e['met'], 'metrics.json'))); env = m['envelope']
    for key, ls, lab in [('EnhancedGRU', '-', 'BiGRU-A'), ('RainGRU', '--', 'RainGRU'), ('CCD', ':', 'CCD')]:
        if key not in env:
            continue
        c = np.array(env[key]['centers']); a = np.array(env[key]['auc'], dtype=float); ok = np.isfinite(a)
        ax.plot(c[ok], a[ok], ls=ls, marker='o' if key == 'EnhancedGRU' else None, ms=3.2, color=e['col'] if key != 'CCD' else '#777777', lw=1.3)
    bins = env['EnhancedGRU']['bins']; share = np.array([b['flood_share'] for b in bins]); c = np.array(env['EnhancedGRU']['centers'])
    ax2 = ax.twinx()
    ax2.bar(c, share, width=np.diff(np.r_[bins[0]['lo'], [b['hi'] for b in bins]]) * 0.9, color=e['col'], alpha=0.12, lw=0)
    ax2.set_ylim(0, 0.7); ax2.tick_params(length=2)
    ax.axhline(0.5, color='k', lw=0.6, ls=':')
    ax.set_ylim(0.4, 0.9); ax.set_xlim(0.1, 0.96); ax.tick_params(length=2)
    ax.set_zorder(ax2.get_zorder() + 1); ax.patch.set_visible(False)
    for s in ['top']:
        ax.spines[s].set_visible(False); ax2.spines[s].set_visible(False)
    return ax2


def draw_strata_map(ax, e, ticks=True, furn=True):
    base = baseline_of(e); W, S, E, N, ref = ref_bounds(e)
    ax.imshow(base, cmap=STRATA_CMAP, norm=STRATA_NORM, extent=(W, E, S, N), interpolation='nearest')
    edge = ref & ~ndimage.binary_erosion(ref)
    ov = np.zeros(ref.shape + (4,)); ov[edge] = (0, 0, 0, 1)
    ax.imshow(ov, extent=(W, E, S, N), interpolation='nearest', zorder=3)
    m = json.load(open(os.path.join(R, e['met'], 'metrics.json'))); st = m['stratified']['EnhancedGRU']
    aucs = [s['auc'] for s in st]; shares = [s['flood_share'] for s in st]
    if furn:
        deg_map_furniture(ax, W, S, E, N, ticks=ticks)
        km = 10 if (E - W) > 0.5 else 5
        nx = E - 0.08 * (E - W)
        north(ax, nx, N - 0.22 * (N - S), N - 0.06 * (N - S))
    return aucs, shares


def fmt(v):
    return 'n/a' if not np.isfinite(v) else f'{v:.2f}'


def draw_hist(ax, e, ref_label=False):
    base = baseline_of(e); _, _, _, _, ref = ref_bounds(e)
    bf, bn = base[ref], base[~ref]; bins = np.linspace(0, 1, 41)
    ax.hist(bn, bins=bins, density=True, color='#b8c4d6', alpha=0.9)
    ax.hist(bf, bins=bins, density=True, histtype='step', color=e['col'], lw=1.6)
    ax.axvline(0.45, color='k', lw=0.6, ls=':'); ax.axvline(0.60, color='k', lw=0.6, ls=':')
    ax.set_xlim(0, 1); ax.tick_params(length=2)
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)
    return float(bf.mean()), float(base.mean()), float((bf < 0.45).mean())


def fig91011_merged():
    """S5 candidate: Figures 9, 10 and 11 as one figure, one row per event: (a) envelope, (b) stratum map, (c) baseline distribution."""
    fw = 6.3; rowh = 1.0; gap = 0.46; top = 0.30; bot = 1.22
    fh = top + 5 * rowh + 4 * gap + bot
    fig = plt.figure(figsize=(fw, fh))
    xe, we = 0.55, 1.90
    xm, wm = 3.30, 1.45
    xh, wh = 5.02, 1.24
    stats = []
    for i, e in enumerate(EV):
        yb = fh - top - (i + 1) * rowh - i * gap
        ax = axi(fig, xe, yb, we, rowh)
        ax2 = draw_envelope(ax, e)
        ax.text(0.03, 0.97, e['name'], transform=ax.transAxes, fontsize=FONT, fontweight='bold', color=e['col'], va='top', ha='left')
        ax.set_ylabel('ROC-AUC within bin')
        ax2.set_ylabel('share of reference pixels')
        if i == 4:
            ax.set_xlabel('baseline coherence')
        else:
            ax.set_xticklabels([])
        axm = axi(fig, xm, yb, wm, rowh); axm.set_anchor('C')
        aucs, shares = draw_strata_map(axm, e, ticks=False)
        axm.set_xlabel(f'AUC {fmt(aucs[0])} / {fmt(aucs[1])} / {fmt(aucs[2])}\nreference share {100 * shares[0]:.1f} / {100 * shares[1]:.1f} / {100 * shares[2]:.1f} %', labelpad=3)
        axh = axi(fig, xh, yb, wh, rowh)
        mr, ms, low = draw_hist(axh, e)
        axh.set_xlabel(f'ref {mr:.2f}, scene {ms:.2f}\n{100 * low:.1f}% of ref below 0.45', labelpad=3)
        axh.set_yticklabels([])
        if i == 0:
            ax.set_title('(a) applicability envelope', loc='left', pad=4)
            axm.set_title('(b) applicability map', loc='left', pad=4)
            axh.set_title('(c) baseline coherence', loc='left', pad=4)
        stats.append((e['name'], aucs, shares, mr, ms, low))
    fig.legend(handles=[
        Line2D([0], [0], color='k', marker='o', ms=3.2, lw=1.3, label='BiGRU-A z-score'),
        Line2D([0], [0], color='k', ls='--', lw=1.3, label='RainGRU z-score'),
        Line2D([0], [0], color='#777777', ls=':', lw=1.3, label='CCD coherence loss'),
        Patch(fc='#999999', alpha=0.3, label='share of reference pixels in the bin (right axis)'),
        Patch(fc='#e8a48f', ec='#999999', label='low stratum (< 0.45)'), Patch(fc='#f2d27a', ec='#999999', label='mid (0.45 to 0.60)'),
        Patch(fc='#8fc98f', ec='#999999', label='high (0.60 and above)'), Patch(fc='none', ec='k', label='reference outline'),
        Patch(fc='#b8c4d6', label='non-reference pixels'), Line2D([0], [0], color='#555555', lw=1.6, label='reference pixels (event colour)')],
        loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0), columnspacing=1.0, handlelength=1.4, labelspacing=0.25, borderaxespad=0.1)
    save(fig, 'F09_10_11_merged_applicability.png')
    for s in stats:
        print('F9-11 merged', s[0], 'AUC', [round(float(a), 3) for a in s[1]], 'share%', [round(100 * float(a), 1) for a in s[2]], 'ref/scene', round(s[3], 2), round(s[4], 2), 'low%', round(100 * s[5], 1))


def fig9():
    fig, axes = plt.subplots(2, 3, figsize=(6.25, 4.6))
    axes = axes.ravel()
    for k, (ax, e) in enumerate(zip(axes, EV)):
        ax2 = draw_envelope(ax, e)
        ax.set_title(e['name'], loc='left', color=e['col'], fontweight='bold')
        if k in (2, 4):
            ax2.set_ylabel('share of reference pixels')
        else:
            ax2.set_yticklabels([])
        if k in (0, 3):
            ax.set_ylabel('ROC-AUC within bin')
        if k in (3, 4):
            ax.set_xlabel('baseline coherence')
    axes[5].axis('off')
    axes[5].legend(handles=[Line2D([0], [0], color='k', marker='o', ms=3.2, lw=1.3, label='BiGRU-A z-score'), Line2D([0], [0], color='k', ls='--', lw=1.3, label='RainGRU z-score'),
                            Line2D([0], [0], color='#777777', ls=':', lw=1.3, label='CCD coherence loss'), Line2D([0], [0], color='k', ls=':', lw=0.6, label='chance'),
                            Patch(fc='#999999', alpha=0.3, label='share of reference pixels (right axis)')], loc='center left', bbox_to_anchor=(0.12, 0.5), frameon=False)
    fig.tight_layout(w_pad=1.0, h_pad=1.2)
    save(fig, 'F09_envelope.png')


def fig10():
    fw, fh = 6.3, 5.45
    fig = plt.figure(figsize=(fw, fh))
    boxes = [(0.42, 3.05, 1.9, 1.9), (2.62, 3.05, 1.9, 1.9), (0.42, 0.45, 1.9, 1.75), (2.62, 0.45, 1.9, 1.75), (4.78, 0.45, 1.4, 4.5)]
    table = []
    for e, (l, b, w, h) in zip(EV, boxes):
        ax = axi(fig, l, b, w, h); ax.set_anchor('NW')
        aucs, shares = draw_strata_map(ax, e, ticks=True)
        table.append((e['name'], aucs, shares))
        ax.set_title(f"({LETTER[e['name']]}) {e['name']}\nstratum AUC {fmt(aucs[0])} / {fmt(aucs[1])} / {fmt(aucs[2])}\n"
                     f"share {100 * shares[0]:.1f} / {100 * shares[1]:.1f} / {100 * shares[2]:.1f} %", fontsize=FONT, loc='left', pad=3)
    fig.legend(handles=[Patch(fc='#e8a48f', ec='#999999', label='low baseline coherence (< 0.45)'), Patch(fc='#f2d27a', ec='#999999', label='mid (0.45 to 0.60)'),
                        Patch(fc='#8fc98f', ec='#999999', label='high (0.60 and above)'), Patch(fc='none', ec='k', label='reference damage outline')],
               loc='lower center', ncol=2, frameon=True, bbox_to_anchor=(0.5, 0.0))
    save(fig, 'F10_applicability_maps.png')
    for t in table:
        print('F10', t[0], 'AUC', np.round(np.array(t[1], float), 3), 'share %', np.round(100 * np.array(t[2], float), 1))


def fig11():
    fig, axes = plt.subplots(1, 5, figsize=(6.3, 2.75), sharey=True)
    for ax, e in zip(axes, EV):
        mr, ms, low = draw_hist(ax, e)
        ax.set_title(f"{e['name']}\nref {mr:.2f}, scene {ms:.2f}\n{100 * low:.1f}% of ref < 0.45", loc='left', color=e['col'], fontsize=FONT)
        ax.set_xlabel('baseline coherence', fontsize=FONT)
        ax.set_xticks([0, 0.5, 1.0]); ax.set_xticklabels(['0', '0.5', '1'])
    axes[0].set_ylabel('density')
    fig.legend(handles=[Patch(fc='#b8c4d6', label='non-reference pixels'), Line2D([0], [0], color='#555555', lw=1.6, label='reference pixels (event colour)')],
               loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(w_pad=0.6, rect=(0, 0.07, 1, 1))
    save(fig, 'F11_labels_vs_scene.png')


# ------------------------------------------------------------------------------------------------ Figure 13
def fig13():
    e = EV[4]
    sk = os.path.join(R, 'outputs_maps_sikkim'); a = np.load(os.path.join(sk, 'arrays.npz')); m = json.load(open(os.path.join(sk, 'metrics.json')))
    W, S, E, N, _ = ref_bounds(e)
    from matplotlib.cm import ScalarMappable
    fw, fh = 6.3, 4.35
    fig = plt.figure(figsize=(fw, fh))
    pw, ph = 1.55, 2.85
    ax1 = axi(fig, 0.45, 0.95, pw, ph); ax2 = axi(fig, 0.45 + pw + 0.20, 0.95, pw, ph); ax3 = axi(fig, 0.45 + 2 * (pw + 0.20) + 0.42, 0.95, 1.52, ph)
    img, ext = cx.bounds2img(W, S, E, N, ll=True, zoom=11, source=cx.providers.Esri.WorldShadedRelief)
    for ax in (ax1, ax2):
        ax.imshow(img, extent=ext, interpolation='bilinear')
    x0, y0 = tf.transform(W, S); x1, y1 = tf.transform(E, N); mext = (x0, x1, y0, y1)
    ax1.imshow(a['co_coh'], cmap='gray', vmin=0, vmax=float(np.percentile(a['co_coh'], 98)), extent=mext, interpolation='nearest', alpha=0.8)
    ax1.set_title('(a) co-event coherence\n2023-10-02 to 10-14', fontsize=FONT, loc='left', pad=3)
    z = a['z_rain']; zz = np.where(z > 1.0, z, np.nan)
    ax2.imshow(zz, cmap='YlOrRd', vmin=1, vmax=6, extent=mext, interpolation='nearest', alpha=0.9, zorder=2)
    ref = a['ref'].astype(bool); dil = ndimage.binary_dilation(ref, iterations=2); edge = dil & ~ndimage.binary_erosion(dil)
    ov = np.zeros(ref.shape + (4,)); ov[edge] = (0.0, 0.25, 1.0, 1.0)
    ax2.imshow(ov, extent=mext, interpolation='nearest', zorder=3)
    ax2.set_title(f'(b) RainGRU z-score above 1\nAUC {m["metrics"]["RainGRU"]["auc"]:.3f}', fontsize=FONT, loc='left', pad=3)
    towns = [('Chungthang', 88.643, 27.605, -3, 3), ('Mangan', 88.532, 27.508, 3, 2), ('Singtam', 88.527, 27.235, 3, 2), ('Rangpo', 88.531, 27.176, 3, -9)]
    for k, ax in enumerate((ax1, ax2)):
        ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
        corner_ticks(ax, x0, x1, y0, y1, W, S, E, N)
        sx0, sy0 = tf.transform(W + 0.06 * (E - W), S + 0.04 * (N - S)); sx1, _ = tf.transform(W + 0.06 * (E - W) + 5 / (111.32 * math.cos(math.radians(0.5 * (S + N)))), S + 0.04 * (N - S))
        scalebar(ax, sx0, sy0 + (y1 - y0) * 0.012, sx1 - sx0, '5 km', color='white', halo=True)
        nx, ny = tf.transform(E - 0.12 * (E - W), N - 0.12 * (N - S)); _, ny2 = tf.transform(E - 0.12 * (E - W), N - 0.03 * (N - S))
        north(ax, nx, ny, ny2, color='white', halo=True)
        for nm, lo, la, dx, dy in towns:
            px, py = tf.transform(lo, la)
            ax.plot(px, py, 'o', ms=3, mfc='white', mec='k', mew=0.6, zorder=5)
            ax.annotate(nm, (px, py), xytext=(dx, dy), textcoords='offset points', fontsize=FONT, color='white', zorder=6, path_effects=STROKE, ha='left' if dx >= 0 else 'right')
    cax = axi(fig, 0.45 + pw + 0.20, 0.42, pw, 0.12)
    cb = fig.colorbar(ScalarMappable(cmap='YlOrRd', norm=plt.Normalize(1, 6)), cax=cax, orientation='horizontal')
    cb.set_label('damage z-score', fontsize=FONT, labelpad=1); cb.ax.tick_params(labelsize=FONT)
    st = m['stratified']['RainGRU']; labels = ['low\n< 0.45', 'mid\n0.45 to 0.60', 'high\n≥ 0.60']
    aucs = [s['auc'] for s in st]; share = [s['flood_share'] for s in st]; xs = np.arange(3)
    ax3.bar(xs - 0.19, aucs, 0.38, color='#8a5ca8', label='ROC-AUC in stratum')
    ax3.bar(xs + 0.19, share, 0.38, color='#c9b4dc', label='share of reference pixels')
    for x, v in zip(xs, aucs):
        ax3.text(x - 0.19, v + 0.01, f'{v:.2f}', ha='center', fontsize=FONT)
    for x, v in zip(xs, share):
        ax3.text(x + 0.19, v + 0.01, f'{100 * v:.1f}%', ha='center', fontsize=FONT, rotation=90, va='bottom')
    ax3.axhline(0.5, color='k', lw=0.6, ls=':')
    ax3.set_xticks(xs); ax3.set_xticklabels(labels); ax3.set_ylim(0, 1.18); ax3.set_ylabel('ROC-AUC or share')
    ax3.set_title('(c) skill by baseline-coherence stratum', fontsize=FONT, loc='left', pad=3)
    ax3.legend(frameon=False, loc='upper left', bbox_to_anchor=(0.0, 1.0), handlelength=1.0)
    for s in ['top', 'right']:
        ax3.spines[s].set_visible(False)
    fig.text(0.45 / fw, -0.12 / fh, 'Relief: Esri World Shaded Relief. Blue outline: surface-change reference along the Teesta corridor'+chr(10)+'(dilated by two pixels for visibility).', fontsize=FONT, color='#333333', va='top')
    save(fig, 'F13_sikkim_composite.png')
    print('F13c RainGRU stratum AUC', np.round(aucs, 3), 'share %', np.round(100 * np.array(share), 1))


# ------------------------------------------------------------------------------------------------ share check
def check_shares():
    """Independent recomputation of the Sikkim stratum shares from the coherence rasters and the reference raster."""
    e = EV[4]; base = baseline_of(e); _, _, _, _, ref = ref_bounds(e)
    sh = [float(((base[ref] >= lo) & (base[ref] < hi)).mean() * 100) for lo, hi in [(0, .45), (.45, .6), (.6, 1.0001)]]
    m = json.load(open(os.path.join(R, e['met'], 'metrics.json')))
    st = [100 * s['flood_share'] for s in m['stratified']['EnhancedGRU']]
    print('Sikkim shares recomputed %', [round(x, 2) for x in sh], 'stored %', [round(x, 2) for x in st], 'sum', round(sum(sh), 2))


# ------------------------------------------------------------------------------------------------ Figure 5 (pipeline schematic)
def fig5():
    """Pipeline schematic rebuilt from the first version's builder with every text at 8 pt at 6.3 in width.
    Same boxes, texts and flows; lanes are stacked (inputs, RainGRU pipeline, baselines, evaluation) instead of side by side.
    Algorithm labels follow the revised numbering (old 1->S1, 2->S2, 3->S3, 4->1, 5->S4, 6->2, 7->S5, 8->S6)."""
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    from matplotlib.path import Path
    import matplotlib.patches as mpatches
    Wd, Hd = 6.3, 6.78
    fig = plt.figure(figsize=(Wd, Hd))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, Wd); ax.set_ylim(Hd, 0); ax.axis('off')
    boxes = []

    def T(x, y, s_, **kw):
        return ax.text(x, y, s_, fontsize=FONT, **kw)

    def group(x, y, w, h, title, fc, ec, tc, right=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.07', fc=fc, ec=ec, lw=0.9, ls=(0, (4, 3))))
        if right:
            T(x + w - 0.3, y + 0.15, title, fontweight='bold', color=tc, va='center', ha='right')
        else:
            T(x + 0.1, y + 0.15, title, fontweight='bold', color=tc, va='center', ha='left')

    def box(x, y, w, h, title, lines, fc, ec, lw=1.0):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.05', fc=fc, ec=ec, lw=lw))
        T(x + w / 2, y + 0.17, title, fontweight='bold', ha='center', va='center', color='#1E2A3B')
        for i, ln in enumerate(lines):
            boxes.append((T(x + w / 2, y + 0.34 + 0.155 * i, ln, ha='center', va='center', color='#2B3648'), w))

    def edge(pts, color, dashed=False, label=None, lpos=None, lha='center', arrow=True):
        codes = [Path.MOVETO] + [Path.LINETO] * (len(pts) - 1)
        ax.add_patch(mpatches.PathPatch(Path(pts, codes), fc='none', ec=color, lw=1.0, ls=(0, (5, 3)) if dashed else '-',
                                        capstyle='round', joinstyle='round'))
        if arrow:
            (x0, y0), (x1, y1) = pts[-2], pts[-1]
            ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=8, color=color, lw=0, shrinkA=0, shrinkB=0))
        if label:
            T(lpos[0], lpos[1], label, color=color, ha=lha, va='center', bbox=dict(fc='white', ec='none', pad=0.8, alpha=0.95), zorder=6)

    B, G, R, P = '#3A4A63', '#2F5D2F', '#8C5A44', '#6A4C8A'
    group(0.05, 0.05, 6.2, 1.12, 'Inputs', '#F4F7FB', '#9AA8BD', '#3A4A63')
    group(0.05, 1.5, 6.2, 2.0, 'RainGRU pipeline (Algorithms 1 and 2; S1, S3 to S5)', '#F7F4FA', '#B49CC7', '#4E3A63', right=True)
    group(0.05, 3.95, 6.2, 1.12, 'Baselines, identical protocol', '#FBF5F1', '#D0A88F', '#6B4A36')
    group(0.05, 5.5, 6.2, 1.2, 'Evaluation (Alg. S6)', '#F3F8F3', '#8FB08F', '#2F5D2F')

    bw, bh = 1.75, 0.62
    X = [0.3, 2.3, 4.3]
    box(X[0], 0.42, bw, bh, 'Sentinel-1 coherence', ['12-day pairs, one orbit', '80 m grid, 13 to 54 pairs'], '#E8EEF4', B)
    box(X[1], 0.42, bw, bh, 'CHIRPS rain', ['3-day antecedent total', 'standardised pre-event'], '#E8EEF4', B)
    box(X[2], 0.42, bw, bh, 'Reference maps', ['amplitude / surface change', 'evaluation only (Alg. S2)'], '#E8EEF4', B)
    box(X[0], 1.85, bw, bh, 'Logit and windows', ['w = 8, pre-event targets', 'rain channel target-aligned'], '#CBD9E8', B)
    box(X[1], 1.85, bw, bh, 'RainGRU forecaster', ['BiGRU + attention, M = 5', 'mean and variance per pixel'], '#E9DDF0', P, lw=1.6)
    box(X[2], 1.85, bw, bh, 'Damage z-score', ['z = (μ − x) / σ', 'positive = coherence loss'], '#CBD9E8', B)
    box(X[1], 2.75, bw, bh, 'Applicability', ['envelope: AUC by baseline', 'applicability map'], '#DDEBD8', G)
    box(X[2], 2.75, bw, bh, 'Otsu threshold', ['floor at z = 2', 'damage-proxy map'], '#DDEBD8', G)
    box(X[0], 4.27, bw, bh, 'CCD', ['γ²(pre) − γ²(co)', 'no training'], '#F5DDD2', R)
    box(X[1], 4.27, bw, bh, 'GRU', ['plain forecaster', 'coherence only'], '#F5DDD2', R)
    box(X[2], 4.27, bw, bh, 'BiGRU-A', ['RainGRU network', 'no rain channel'], '#F5DDD2', R)
    # evaluation box: title plus three text columns
    ax.add_patch(FancyBboxPatch((0.3, 5.85), 5.75, 0.7, boxstyle='round,pad=0,rounding_size=0.05', fc='#DDEBD8', ec=G, lw=1.0))
    T(3.175, 6.02, 'Evaluation', fontweight='bold', ha='center', va='center', color='#1E2A3B')
    cols = [(1.45, ['within-event, 10 seeds', '8 cross-event cases, 5 seeds']), (3.175, ['ROC-AUC, PR-AUC', 'F1 at the Otsu point']), (4.85, ['stratified AUC'])]
    for cx_, ls_ in cols:
        for i, ln in enumerate(ls_):
            T(cx_, 6.22 + 0.155 * i, ln, ha='center', va='center', color='#2B3648')

    cx = [x + bw / 2 for x in X]
    edge([(cx[0], 1.04), (cx[0], 1.85)], B)                                              # coherence -> logit
    edge([(cx[1], 1.04), (cx[1], 1.36), (1.7, 1.36), (1.7, 1.85)], B)                    # rain -> logit
    edge([(X[0] + bw, 2.16), (X[1], 2.16)], B)
    edge([(X[1] + bw, 2.16), (X[2], 2.16)], B)
    edge([(cx[2], 2.47), (cx[2], 2.75)], B)                                              # z -> Otsu
    edge([(4.7, 2.47), (4.7, 2.61), (cx[1], 2.61), (cx[1], 2.75)], G)                    # z -> applicability
    edge([(4.175, 2.61), (4.175, 5.85)], G)                                              # z -> evaluation (branches off the line above)
    edge([(cx[1], 3.37), (cx[1], 3.62), (4.175, 3.62)], G, arrow=False)                  # applicability -> evaluation
    edge([(cx[2], 3.37), (cx[2], 3.62), (4.175, 3.62)], G, arrow=False)                  # Otsu -> evaluation
    edge([(X[0], 0.73), (0.14, 0.73), (0.14, 3.06), (X[1], 3.06)], G, dashed=True, label='baseline coherence', lpos=(0.95, 2.95))
    edge([(1.95, 2.47), (1.95, 4.27)], R)
    edge([(1.95, 3.82), (cx[2], 3.82), (cx[2], 4.27)], R, label='same windows and seeds', lpos=(2.9, 3.82))
    edge([(cx[1], 3.82), (cx[1], 4.27)], R)
    for c_ in (1.95, cx[1], cx[2]):
        edge([(c_, 4.89), (c_, 5.85)], R, dashed=True)
    edge([(X[2] + bw, 0.73), (6.17, 0.73), (6.17, 6.2), (6.05, 6.2)], B, dashed=True, label='scored against', lpos=(6.12, 5.28), lha='right')
    fig.canvas.draw(); rend = fig.canvas.get_renderer(); inv = ax.transData.inverted()
    worst = 0
    for t, w in boxes:
        bb = t.get_window_extent(rend); (x0, _), (x1, _) = inv.transform([(bb.x0, 0), (bb.x1, 0)])
        worst = max(worst, (x1 - x0) / w)
        if x1 - x0 > w - 0.08:
            print('WARNING text wider than box:', t.get_text(), round(x1 - x0, 2), 'box', w)
    print('F5 widest text / box width', round(worst, 2))
    save(fig, 'F05_pipeline.png')


FIGS = dict(fig1=fig1, fig2=fig2, fig3=fig3, fig4=fig4, fig5=fig5, fig34=fig34, fig6=fig6, fig7=fig7, fig8=fig8, fig9=fig9, fig10=fig10, fig11=fig11,
            fig91011=fig91011_merged, fig12=fig12, fig13=fig13, shares=check_shares)

if __name__ == '__main__':
    want = sys.argv[1:] or list(FIGS)
    for k in want:
        FIGS[k]()
