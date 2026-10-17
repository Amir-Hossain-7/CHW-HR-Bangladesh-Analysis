import os
import calendar
import warnings
import numpy as np
import pandas as pd
import xarray as xr
import geopandas as gpd
import shapely
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.interpolate import RectBivariateSpline

warnings.filterwarnings("ignore")

if not os.path.exists("/content/drive/MyDrive"):
    from google.colab import drive
    drive.mount("/content/drive")

# ---------------- settings ----------------
BASE = "/content/drive/MyDrive/Paper_Revision"
GRIB = f"{BASE}/tp.grib"
SHP = f"{BASE}/ne_10m_admin_0_countries_bdg.shp"
OUT = f"{BASE}/figures"
os.makedirs(OUT, exist_ok=True)

Y0, Y1 = 1991, 2024
SEASON = (3, 4, 5)
CLASS_STEP = 100            # mm per class
FINE_RES = 0.02             # degree, for smooth interpolation
MIN_COVER = 0.95            # a year is used if >= 95% of MAM hours exist
BD_UTC_OFFSET_HOURS = 6
CMAP = plt.cm.Blues
LEGEND_TITLE = "Pre-monsoon Mean Rainfall (mm)"
DPI = 400


# ---------------- save helper (PNG + TIFF together) ----------------
def _save_fig(fig, name):
    png = os.path.join(OUT, f"{name}.png")
    tiff = os.path.join(OUT, f"{name}.tiff")
    fig.savefig(png, dpi=DPI, bbox_inches="tight", facecolor="white")
    fig.savefig(tiff, dpi=DPI, bbox_inches="tight", facecolor="white",
                format="tiff", pil_kwargs={"compression": "tiff_lzw"})
    print(f"Saved: {png}\nSaved: {tiff}")


# ---------------- Bangladesh boundary ----------------
def load_bangladesh(path):
    gdf = gpd.read_file(path)
    if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs(4326)
    sel = None
    for col in ["ADMIN", "NAME", "NAME_EN", "NAME_LONG", "SOVEREIGNT", "ISO_A3", "ADM0_A3"]:
        if col in gdf.columns:
            m = gdf[col].astype(str).str.contains("Bangladesh|BGD", case=False, regex=True)
            if m.any():
                sel = gdf[m]
                break
    if sel is None:
        if len(gdf) == 1:
            sel = gdf
        else:
            raise ValueError("Bangladesh feature not found. Columns: %s" % list(gdf.columns))
    return shapely.union_all(list(sel.geometry))


geom = load_bangladesh(SHP)
minx, miny, maxx, maxy = geom.bounds

# ---------------- ERA5 tp (hourly) ----------------
ds = xr.open_dataset(GRIB, engine="cfgrib", backend_kwargs={"indexpath": ""})
lat = ds["latitude"].values
lon = ds["longitude"].values
vt = ds["valid_time"].values
arr = ds["tp"].values.astype("float32")

if lat[0] > lat[-1]:
    lat = lat[::-1]
    arr = arr[:, :, ::-1, :]

arr[arr > 1e30] = np.nan
arr = np.clip(arr, 0, None)

sample = arr[: min(arr.shape[0], 800)]
frac_dec = np.nanmean(np.diff(sample, axis=1) < -1e-7)
mode = "hourly" if frac_dec > 0.005 else "cumulative"
print("tp step type:", mode)
if mode == "cumulative":
    arr = np.clip(np.diff(arr, axis=1, prepend=0.0), 0, None).astype("float32")

nlat, nlon = len(lat), len(lon)
arr = arr.reshape(-1, nlat, nlon)
vt = vt.reshape(-1)
vt_u, idx = np.unique(vt, return_index=True)
arr = arr[idx]
vt = vt_u

local_dt = pd.to_datetime(vt) + pd.Timedelta(hours=BD_UTC_OFFSET_HOURS)
local_date = local_dt.floor("D")
keep = ((local_date.year >= Y0) & (local_date.year <= Y1)
        & np.isin(local_date.month, SEASON))
arr = arr[keep]
local_date = local_date[keep]
print("ERA5 hours used (MAM):", len(local_date))

# ---------------- MAM mean total per year ----------------
exp_h = sum(calendar.monthrange(2001, m)[1] for m in SEASON) * 24
yr_arr = np.asarray(local_date.year)
tot = []
for y in range(Y0, Y1 + 1):
    sel = yr_arr == y
    if sel.sum() >= MIN_COVER * exp_h:
        tot.append(np.nansum(arr[sel], axis=0, dtype="float64") * (exp_h / sel.sum()))
    else:
        print("Year skipped (incomplete MAM):", y)
pre = np.mean(tot, axis=0) * 1000.0
print("Years used: %d" % len(tot))

spline = RectBivariateSpline(lat, lon, np.nan_to_num(pre), kx=3, ky=3)
flon = np.arange(minx - 0.05, maxx + 0.05, FINE_RES)
flat = np.arange(miny - 0.05, maxy + 0.05, FINE_RES)
fine = np.clip(spline(flat, flon), 0, None)
FLON, FLAT = np.meshgrid(flon, flat)
inside = shapely.contains_xy(geom, FLON, FLAT)
fine_m = np.where(inside, fine, np.nan)
print("MAM rainfall inside Bangladesh (mm): min %.0f, max %.0f, mean %.0f" % (
    np.nanmin(fine_m), np.nanmax(fine_m), np.nanmean(fine_m)))

# ---------------- classes and colors (blue gradient) ----------------
vmin, vmax = np.nanmin(fine_m), np.nanmax(fine_m)
lo = np.floor(vmin / CLASS_STEP) * CLASS_STEP
hi = np.ceil(vmax / CLASS_STEP) * CLASS_STEP
if hi <= lo:
    hi = lo + CLASS_STEP
levels = np.arange(lo, hi + CLASS_STEP, CLASS_STEP)
ncls = len(levels) - 1
colors = CMAP(np.linspace(0.15, 0.95, ncls))

labels = []
for k in range(ncls):
    a = int(levels[k])
    b = int(levels[k + 1])
    if k == ncls - 1:
        b = min(b, int(round(vmax)))        # last class ends at the real maximum
    labels.append("%d - %d" % (a, b))

# ---------------- figure: map (left) + legend panel (right) ----------------
fig, (ax1, axl) = plt.subplots(1, 2, figsize=(11.5, 8.5), constrained_layout=True,
                               gridspec_kw={"width_ratios": [1.6, 0.6]},
                               facecolor="white")

ax1.contourf(FLON, FLAT, fine_m, levels=levels, colors=colors)
gpd.GeoSeries([geom], crs=4326).boundary.plot(ax=ax1, color="black", linewidth=0.6)
ax1.set_xlim(minx - 0.15, maxx + 0.15)
ax1.set_ylim(miny - 0.65, maxy + 0.20)       # extra space at the bottom for the scale bar
ax1.set_aspect(1.0 / np.cos(np.deg2rad((miny + maxy) / 2.0)))
ax1.axis("off")

# scale bar (lower left, in the empty area)
y_sb = miny - 0.30
x_sb = minx + 0.05
kmdeg = 111.32 * np.cos(np.deg2rad(y_sb))
for k in range(4):
    ax1.add_patch(plt.Rectangle((x_sb + k * 50.0 / kmdeg, y_sb), 50.0 / kmdeg, 0.05,
                                facecolor="black" if k % 2 == 0 else "white",
                                edgecolor="black", linewidth=0.6))
for km, lab in [(0, "0"), (100, "100"), (200, "200 km")]:
    ax1.text(x_sb + km / kmdeg, y_sb - 0.07, lab, ha="center", va="top",
             fontsize=10, fontweight="bold")

# north arrow (upper right)
xa = maxx + 0.02
ya = maxy - 1.2
ax1.annotate("", xy=(xa, ya + 0.6), xytext=(xa, ya),
             arrowprops=dict(arrowstyle="-|>", color="black", lw=1.5))
ax1.text(xa, ya + 0.68, "N", ha="center", va="bottom", fontsize=13, fontweight="bold")

# legend on the right (low values at the top, like the reference figure)
axl.axis("off")
handles = [Patch(facecolor=colors[k], edgecolor="black", linewidth=0.6, label=labels[k])
           for k in range(ncls)]
leg = axl.legend(handles=handles, loc="center left", frameon=False, fontsize=11,
                 title=LEGEND_TITLE, title_fontsize=12, handlelength=1.6,
                 handleheight=1.2, labelspacing=0.5, borderaxespad=0.0)
leg.get_title().set_fontweight("bold")
leg._legend_box.align = "left"

_save_fig(fig, "Fig_MAM_ERA5_spatial_map_%d_%d" % (Y0, Y1))
plt.show()
print("\nSaved in:", OUT)