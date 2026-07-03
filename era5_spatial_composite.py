# SPATIAL COMPOSITE ANALYSIS WITH BOOTSTRAP RESAMPLING
# CHW-HR Paper - Bangladesh MAM 1991-2024
#
# Outputs required for this run:
#   Fig_6   -> combined VIMD/TCRW/MF 3x3 composite figure
#   S6_Fig  -> T2M per-parameter bootstrap composite
#   S7_Fig  -> RH per-parameter bootstrap composite
#   S8_Fig  -> CIN per-parameter bootstrap composite
#   S9_Fig  -> ET per-parameter bootstrap composite
# CAPE per-parameter figure is not needed for this output set and has been removed.
# VIMD/TCRW/MF individual per-parameter figures are not needed either
# (they are already shown inside the Fig_6 combined figure); their underlying
# data is still computed since Fig_6 depends on it.
#
# Every figure saves BOTH .png and .tiff (via _save_fig helper).
#
# ARROW-DIRECTION NOTE (kept from prior revision):
# In the MF difference panel, the quiver arrows show the CHW-HR composite's
# OWN flow direction (chw_uq, chw_vq), not the vector difference
# (chw - non). The shading/contours in the difference panel are UNCHANGED
# and still show the statistically-tested CHW-HR minus Non-CHW-HR
# difference. No statistics or underlying data were changed by this -
# only which pre-computed vector is passed to the quiver call.

import os
import warnings
import pickle
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import geopandas as gpd
from scipy import stats
from concurrent.futures import ThreadPoolExecutor, as_completed

warnings.filterwarnings('ignore')
plt.rcParams.update({'font.family': 'DejaVu Sans'})

# JAX / TPU setup
try:
    import jax
    import jax.numpy as jnp
    JAX_OK = True
    print(f"  JAX backend : {jax.default_backend()}")
    print(f"  JAX devices : {jax.devices()}")
    os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
    os.environ.setdefault('XLA_PYTHON_CLIENT_MEM_FRACTION', '0.85')
except ImportError:
    JAX_OK = False
    print("  JAX not available - falling back to NumPy (slower)")

N_WORKERS = min(8, (os.cpu_count() or 4))

# configuration
BASE = '/content/drive/MyDrive/Paper_Revision_Percentile/Grib'

# output folder as required by journal (Fig 6 + Supplementary 6,7,8,9)
OUT_DIR = '/content/drive/MyDrive/Journal_Requirments/Figure_6&Supplementary_6_7_8_9'
os.makedirs(OUT_DIR, exist_ok=True)

# checkpoint stays with the rest of the analysis outputs, separate from OUT_DIR
CKPT_DIR = os.path.join(BASE, 'ERA5_Merged_Analysis', 'Spatial_Bootstrap')
os.makedirs(CKPT_DIR, exist_ok=True)

MERGED_PKL = os.path.join(BASE, 'ERA5_Merged_Analysis', 'merged_analysis_checkpoint.pkl')
PKL_PATH   = os.path.join(CKPT_DIR, 'spatial_bootstrap_checkpoint.pkl')
SHP_PATH   = os.path.join(BASE, 'ne_10m_admin_0_countries_bdg.shp')

CIN_FILE  = os.path.join(BASE, 'CIN.grib')
VIMD_FILE = os.path.join(BASE, 'VIMD.grib')
TCRW_FILE = os.path.join(BASE, 'Total_Column_Rain.grib')
T2M_FILE  = os.path.join(BASE, '2mT.grib')
ET_FILE   = os.path.join(BASE, 'ET.grib')

QUV_FILES = [
    os.path.join(BASE, 'Q_U_V_1991_2010_March.grib'),
    os.path.join(BASE, 'Q_U_V_1991_2010_April.grib'),
    os.path.join(BASE, 'Q_U_V_1991_2010_May.grib'),
    os.path.join(BASE, 'Q_U_V_2011_2024_March.grib'),
    os.path.join(BASE, 'Q_U_V_2011_2024_April.grib'),
    os.path.join(BASE, 'Q_U_V_2011_2024_May.grib'),
]

RH_FILES = [
    os.path.join(BASE, 'RH_March.grib'),
    os.path.join(BASE, 'RH_April_May.grib'),
]

# domain
LAT_MIN, LAT_MAX = 20.5, 26.8
LON_MIN, LON_MAX = 87.7, 93.0

# CAPE removed - not part of the required output set
ALL_PARAMS       = ['cin', 'vimd', 'tcrw', 't2m', 'mf', 'rh', 'et']
COMBINED_PARAMS  = ['vimd', 'tcrw', 'mf']       # used only in the Fig_6 combined figure
SUPP_PARAMS      = ['t2m', 'rh', 'cin', 'et']   # individual per-parameter figures needed

# bootstrap config
N_BOOTSTRAP = 1000
RANDOM_SEED = 42
ALPHA       = 0.05
N_CHW       = 259

# dpi kept identical to each original script (only figsize/fonts are scaled)
DPI_PER_PARAM = 600
DPI_COMBINED  = 400
SCALE         = 0.6   # figsize/font scale factor applied to both figure types

# variable metadata for the required per-parameter figures (S6/S7/S8/S9)
_PARAM_META = {
    'cin' : dict(title='CIN',             unit='J kg⁻¹',
                 cmap_abs='PuBu_r',   cmap_diff='RdBu_r', fig_file='S8_Fig'),
    't2m' : dict(title='2m Temperature',  unit='°C',
                 cmap_abs='RdYlBu_r', cmap_diff='RdBu_r', fig_file='S6_Fig'),
    'rh'  : dict(title='Relative Humidity (850 hPa)', unit='%',
                 cmap_abs='YlGnBu',   cmap_diff='BrBG',   fig_file='S7_Fig'),
    'et'  : dict(title='Evaporation',     unit='m day⁻¹',
                 cmap_abs='Greens',   cmap_diff='BrBG',   fig_file='S9_Fig'),
}

# metadata override used ONLY by the combined 3x3 figure (matches the original
# combined-figure script, which intentionally used RdBu_r for the diff panels
# instead of each parameter's own diverging colormap)
_COMBINED_META = {
    'vimd': dict(title='VIMD', unit='kg m⁻² s⁻¹', cmap_abs='BrBG_r', cmap_diff='RdBu_r'),
    'tcrw': dict(title='TCRW', unit='kg m⁻²',      cmap_abs='Blues',  cmap_diff='RdBu_r'),
    'mf'  : dict(title='850 hPa Moisture Flux', unit='kg kg⁻¹ m s⁻¹',
                 cmap_abs='YlGnBu', cmap_diff='RdBu_r'),
}
ROW_LABELS = ['(a)', '(b)', '(c)',   # VIMD row
              '(d)', '(e)', '(f)',   # TCRW row
              '(g)', '(h)', '(i)']   # MF row

STEP_KEYS = (
    ['groups', 'shapefile'] +
    [f'grid_{p}' for p in ALL_PARAMS] +
    [f'boot_{p}' for p in ALL_PARAMS]
)


# save helper - PNG + TIFF, every figure

def _save_fig(fig, basename, dpi):
    # saves the given figure as both PNG and TIFF using the required journal filename
    png_path  = os.path.join(OUT_DIR, f'{basename}.png')
    tiff_path = os.path.join(OUT_DIR, f'{basename}.tiff')
    fig.savefig(png_path, dpi=dpi, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    fig.savefig(tiff_path, dpi=dpi, bbox_inches='tight',
                facecolor='white', edgecolor='none', format='tiff',
                pil_kwargs={'compression': 'tiff_lzw'})
    print(f'  Saved: {png_path}')
    print(f'  Saved: {tiff_path}')


# domain mask helper

def _mask_to_domain(data2d, lats, lons):
    out = data2d.copy().astype(np.float32)
    lat_bad = (lats < LAT_MIN) | (lats > LAT_MAX)
    out[lat_bad, :] = np.nan
    lon_bad = (lons < LON_MIN) | (lons > LON_MAX)
    out[:, lon_bad] = np.nan
    return out


# checkpoint system

def _ckpt_load(force=False):
    if force or not os.path.exists(PKL_PATH):
        print(f'  {"force=True - fresh start" if force else "no checkpoint - fresh start"}')
        return {}
    try:
        with open(PKL_PATH, 'rb') as f:
            ckpt = pickle.load(f)
        done      = [k for k in STEP_KEYS if k in ckpt]
        remaining = [k for k in STEP_KEYS if k not in ckpt]
        print(f'  Checkpoint: {len(done)}/{len(STEP_KEYS)} done')
        print(f'     Done      : {done}')
        if remaining:
            print(f'     Remaining : {remaining}')
        return ckpt
    except Exception as e:
        print(f'  Checkpoint corrupt ({e}) - fresh start')
        return {}


def _ckpt_save(ckpt, key, value):
    ckpt[key] = value
    with open(PKL_PATH, 'wb') as f:
        pickle.dump(ckpt, f, protocol=pickle.HIGHEST_PROTOCOL)
    mb = os.path.getsize(PKL_PATH) / 1e6
    print(f'  [{key}] saved -> {mb:.1f} MB', flush=True)
    return ckpt


def _done(ckpt, key):
    if key in ckpt:
        print(f'  [{key}] already done - skipping')
        return True
    return False


def _clear_boot_keys(ckpt):
    removed = []
    for k in [f'boot_{p}' for p in ALL_PARAMS]:
        if k in ckpt:
            del ckpt[k]
            removed.append(k)
    if removed:
        with open(PKL_PATH, 'wb') as f:
            pickle.dump(ckpt, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f'  Cleared boot keys: {removed}')
    return ckpt


# domain slice helpers

def _slice_domain_np(data, lats, lons):
    if lats[0] > lats[-1]:
        lat_mask = (lats <= LAT_MAX) & (lats >= LAT_MIN)
    else:
        lat_mask = (lats >= LAT_MIN) & (lats <= LAT_MAX)
    lon_mask = (lons >= LON_MIN) & (lons <= LON_MAX)
    data = data[..., lat_mask, :]
    data = data[..., :, lon_mask]
    return data, lats[lat_mask], lons[lon_mask]


def _slice_domain_xr(da):
    lat = 'latitude' if 'latitude' in da.coords else 'lat'
    lon = 'longitude' if 'longitude' in da.coords else 'lon'
    lats = da[lat].values
    if lats[0] > lats[-1]:
        da = da.sel({lat: slice(LAT_MAX, LAT_MIN)})
    else:
        da = da.sel({lat: slice(LAT_MIN, LAT_MAX)})
    return da.sel({lon: slice(LON_MIN, LON_MAX)})


def _valid_time_to_daily_dict(data3d, valid_times, lats, lons):
    vt_flat = np.asarray(valid_times).ravel()
    if len(vt_flat) != data3d.shape[0]:
        raise ValueError(
            f'valid_time length ({len(vt_flat)}) != data array ({data3d.shape[0]})'
        )
    dates        = pd.DatetimeIndex(vt_flat).normalize()
    unique_dates = np.unique(dates)
    out = {}
    for d in unique_dates:
        mask = dates == d
        slc  = data3d[mask]
        if slc.size > 0:
            out[str(pd.Timestamp(d).date())] = slc.mean(axis=0).astype(np.float32)
    return out


# grib loaders

def load_singlelevel_grid(key, fpath, try_names, k2c=False):
    print(f'  [{key.upper()}] loading {os.path.basename(fpath)} ...', flush=True)
    ds = None
    for sn in try_names:
        try:
            ds  = xr.open_dataset(fpath, engine='cfgrib',
                                  filter_by_keys={'shortName': sn},
                                  backend_kwargs={'indexpath': ''})
            var = sn if sn in ds else list(ds.data_vars)[0]
            break
        except Exception:
            ds = None
    if ds is None:
        try:
            ds  = xr.open_dataset(fpath, engine='cfgrib',
                                  backend_kwargs={'indexpath': ''})
            var = list(ds.data_vars)[0]
        except Exception as e:
            raise RuntimeError(f'[{key}] Could not open {fpath}: {e}')

    lats = ds.coords.get('latitude', ds.coords.get('lat')).values
    lons = ds.coords.get('longitude', ds.coords.get('lon')).values
    data = ds[var].values.astype(np.float32)
    if data.ndim == 2:
        data = data[np.newaxis, ...]
    elif data.ndim > 3:
        data = data.reshape(-1, data.shape[-2], data.shape[-1])

    n_time = data.shape[0]
    vt = None
    for tc in ['valid_time', 'time']:
        if tc not in ds.coords:
            continue
        cand = np.asarray(ds.coords[tc].values)
        if cand.ndim == 1 and cand.shape[0] == n_time:
            vt = cand; break
        if cand.ndim > 1 and cand.size == n_time:
            vt = cand.reshape(-1); break
        if cand.ndim > 1 and cand.shape[0] == n_time:
            vt = cand[(slice(None),) + (0,) * (cand.ndim - 1)]; break
    if vt is None:
        raise RuntimeError(f'[{key}] Could not align time coordinate')

    data, lats_sl, lons_sl = _slice_domain_np(data, lats, lons)
    if k2c and float(data.mean()) > 200:
        data = data - 273.15

    daily = _valid_time_to_daily_dict(data, vt, lats_sl, lons_sl)
    print(f'  [{key.upper()}] OK - {len(daily)} daily grids | '
          f'shape=({len(lats_sl)}, {len(lons_sl)}) | '
          f'mean={np.nanmean([v.mean() for v in daily.values()]):.4g}', flush=True)
    return daily, lats_sl, lons_sl


def load_mf_grid():
    try:
        import cfgrib
    except ImportError:
        print('  [MF] cfgrib not installed - skipping.', flush=True)
        return None, None, None, None, None

    print(f'  [MF] loading {len(QUV_FILES)} QUV files ...', flush=True)
    parts_mag, parts_u, parts_v = [], [], []
    lats_ref = lons_ref = None

    def _load_one(fpath):
        try:
            ds_q = cfgrib.open_dataset(fpath, filter_by_keys={'shortName': 'q'}, indexpath='')
            ds_u = cfgrib.open_dataset(fpath, filter_by_keys={'shortName': 'u'}, indexpath='')
            ds_v = cfgrib.open_dataset(fpath, filter_by_keys={'shortName': 'v'}, indexpath='')

            lat_key = 'latitude' if 'latitude' in ds_q.coords else 'lat'
            lon_key = 'longitude' if 'longitude' in ds_q.coords else 'lon'
            lats = ds_q.coords[lat_key].values
            lons = ds_q.coords[lon_key].values

            vt = None
            for tc in ['valid_time', 'time']:
                if tc in ds_q.coords:
                    vt = np.asarray(ds_q.coords[tc].values)
                    if vt.ndim > 1:
                        vt = np.unique(vt.ravel())
                    break
            if vt is None:
                return None, None, None, None, None, f'No time coord in {os.path.basename(fpath)}'

            q_var = 'q' if 'q' in ds_q else list(ds_q.data_vars)[0]
            u_var = 'u' if 'u' in ds_u else list(ds_u.data_vars)[0]
            v_var = 'v' if 'v' in ds_v else list(ds_v.data_vars)[0]

            q = ds_q[q_var].values.astype(np.float32)
            u = ds_u[u_var].values.astype(np.float32)
            v = ds_v[v_var].values.astype(np.float32)

            if q.ndim == 2: q = q[np.newaxis]
            if u.ndim == 2: u = u[np.newaxis]
            if v.ndim == 2: v = v[np.newaxis]
            if q.ndim > 3:  q = q.reshape(-1, q.shape[-2], q.shape[-1])
            if u.ndim > 3:  u = u.reshape(-1, u.shape[-2], u.shape[-1])
            if v.ndim > 3:  v = v.reshape(-1, v.shape[-2], v.shape[-1])

            q, lats_sl, lons_sl = _slice_domain_np(q, lats, lons)
            u, _, _             = _slice_domain_np(u, lats, lons)
            v, _, _             = _slice_domain_np(v, lats, lons)

            uq    = (u * q).astype(np.float32)
            vq    = (v * q).astype(np.float32)
            mf_3d = np.sqrt(uq**2 + vq**2)

            n_time = mf_3d.shape[0]
            if len(vt) != n_time:
                vt_all = np.asarray(ds_q.coords.get(
                    'valid_time', ds_q.coords.get('time')).values)
                vt = vt_all.ravel()[:n_time]

            daily_mag = _valid_time_to_daily_dict(mf_3d, vt, lats_sl, lons_sl)
            daily_uq  = _valid_time_to_daily_dict(uq,    vt, lats_sl, lons_sl)
            daily_vq  = _valid_time_to_daily_dict(vq,    vt, lats_sl, lons_sl)
            return daily_mag, daily_uq, daily_vq, lats_sl, lons_sl, None
        except Exception as exc:
            return None, None, None, None, None, str(exc)

    with ThreadPoolExecutor(max_workers=min(6, N_WORKERS)) as ex:
        futures = {ex.submit(_load_one, f): f for f in QUV_FILES}
        for fut in as_completed(futures):
            fpath = futures[fut]
            d_mag, d_uq, d_vq, lats_sl, lons_sl, err = fut.result()
            if err:
                print(f'    {os.path.basename(fpath)}: {err}')
            else:
                parts_mag.append(d_mag)
                parts_u.append(d_uq)
                parts_v.append(d_vq)
                if lats_ref is None:
                    lats_ref, lons_ref = lats_sl, lons_sl
                print(f'    ok {os.path.basename(fpath)}: {len(d_mag)} days')

    if not parts_mag:
        print('  [MF] All QUV files failed.', flush=True)
        return None, None, None, None, None

    def _merge_mam(parts):
        merged = {}
        for d in parts:
            merged.update(d)
        return {k: v for k, v in merged.items() if pd.Timestamp(k).month in [3, 4, 5]}

    merged_mag = _merge_mam(parts_mag)
    merged_uq  = _merge_mam(parts_u)
    merged_vq  = _merge_mam(parts_v)
    print(f'  [MF] OK - {len(merged_mag)} daily grids | '
          f'shape=({len(lats_ref)}, {len(lons_ref)})', flush=True)
    return merged_mag, merged_uq, merged_vq, lats_ref, lons_ref


def load_rh_grid():
    print(f'  [RH] loading {len(RH_FILES)} RH files ...', flush=True)
    parts_dict = []
    lats_ref = lons_ref = None

    def _load_one(fpath):
        try:
            ds = xr.open_dataset(fpath, engine='cfgrib',
                                 filter_by_keys={'shortName': 'r'},
                                 backend_kwargs={'indexpath': ''})
            if not ds.data_vars:
                ds = xr.open_dataset(fpath, engine='cfgrib',
                                     backend_kwargs={'indexpath': ''})
            var  = 'r' if 'r' in ds else list(ds.data_vars)[0]
            lats = ds.coords['latitude'].values
            lons = ds.coords['longitude'].values
            vt   = ds.coords['valid_time'].values
            if vt.ndim > 1:
                vt = np.unique(vt.ravel())
            data = ds[var].values.astype(np.float32)
            if data.ndim == 2:
                data = data[np.newaxis, ...]
            data, lats_sl, lons_sl = _slice_domain_np(data, lats, lons)
            daily = _valid_time_to_daily_dict(data, vt, lats_sl, lons_sl)
            return daily, lats_sl, lons_sl, None
        except Exception as exc:
            return None, None, None, str(exc)

    with ThreadPoolExecutor(max_workers=2) as ex:
        futures = {ex.submit(_load_one, f): f for f in RH_FILES}
        for fut in as_completed(futures):
            fpath = futures[fut]
            d, lats_sl, lons_sl, err = fut.result()
            if err:
                print(f'    {os.path.basename(fpath)}: {err}')
            else:
                parts_dict.append(d)
                if lats_ref is None:
                    lats_ref, lons_ref = lats_sl, lons_sl
                print(f'    ok {os.path.basename(fpath)}: {len(d)} days')

    if not parts_dict:
        raise RuntimeError('[RH] All RH files failed to load')

    merged = {}
    for d in parts_dict:
        merged.update(d)
    merged = {k: v for k, v in merged.items() if pd.Timestamp(k).month in [3, 4, 5]}
    print(f'  [RH] OK - {len(merged)} daily grids | '
          f'shape=({len(lats_ref)}, {len(lons_ref)})', flush=True)
    return merged, lats_ref, lons_ref


def load_et_grid():
    print(f'  [ET] loading {os.path.basename(ET_FILE)} ...', flush=True)
    try:
        ds  = xr.open_dataset(ET_FILE, engine='cfgrib',
                              backend_kwargs={'indexpath': ''})
        var = 'e' if 'e' in ds else list(ds.data_vars)[0]
        da  = _slice_domain_xr(ds[var])
        lats = da.coords.get('latitude', da.coords.get('lat')).values
        lons = da.coords.get('longitude', da.coords.get('lon')).values
        arr     = da.values.astype(np.float32)
        zeros   = np.zeros((arr.shape[0], 1, arr.shape[2], arr.shape[3]), dtype=np.float32)
        arr_pad = np.concatenate([zeros, arr], axis=1)
        hourly  = np.diff(arr_pad, axis=1)
        daily_acc = np.abs(hourly.sum(axis=1))
        vt_last = ds['valid_time'].values[:, -1]
        dates   = pd.DatetimeIndex(vt_last).normalize()
        daily = {}
        for i, d in enumerate(dates):
            if pd.Timestamp(d).month not in [3, 4, 5]:
                continue
            key_d = str(pd.Timestamp(d).date())
            val   = daily_acc[i]
            if val.mean() > 0:
                daily[key_d] = val
        print(f'  [ET] OK - {len(daily)} daily grids | '
              f'shape=({len(lats)}, {len(lons)})', flush=True)
        return daily, lats, lons
    except Exception as exc:
        print(f'  [ET] FAILED - {exc}', flush=True)
        return None, None, None


# event groups

def load_event_groups():
    print('  Loading event groups from merged PKL ...', flush=True)
    with open(MERGED_PKL, 'rb') as f:
        data = pickle.load(f)

    hw_df = data['hw_events_era5']

    grp_chw = hw_df[hw_df['is_chwhr'] == True][['hw_start', 'hw_end']].copy()
    grp_chw['start'] = pd.to_datetime(grp_chw['hw_start'])
    grp_chw['end']   = pd.to_datetime(grp_chw['hw_end'])
    grp_chw = grp_chw.reset_index(drop=True)

    grp_non = hw_df[hw_df['is_chwhr'] == False][['hw_start', 'hw_end']].copy()
    grp_non['start'] = pd.to_datetime(grp_non['hw_start'])
    grp_non['end']   = pd.to_datetime(grp_non['hw_end'])
    grp_non = grp_non.reset_index(drop=True)

    print(f'  CHW-HR events : {len(grp_chw)}', flush=True)
    print(f'  Non-CHW-HR    : {len(grp_non)}', flush=True)
    return {'chw': grp_chw, 'non': grp_non}


# event-wise cube builder

def _date_list(start, end):
    return [str(d.date()) for d in pd.date_range(start, end, freq='D')]


def build_event_cube(param_key, daily_dict, grp_df):
    is_mf = (param_key == 'mf')
    grids = []
    matched = 0

    for _, row in grp_df.iterrows():
        dates = _date_list(row['start'], row['end'])
        if is_mf:
            found = [daily_dict[d]['mag'] for d in dates if d in daily_dict]
        else:
            found = [daily_dict[d] for d in dates if d in daily_dict]

        if found:
            event_mean = np.stack(found).mean(axis=0)
            grids.append(event_mean)
            matched += 1

    pct = 100 * matched / len(grp_df) if len(grp_df) > 0 else 0
    print(f'    matched: {matched}/{len(grp_df)} events ({pct:.0f}%)', flush=True)

    if not grids:
        return None
    return np.stack(grids, axis=0).astype(np.float32)


# MF wind vector - event-wise mean (uq / vq) from PKL

def _build_mf_vector_means(grid_mf_data, groups):
    def _cube(grp_df, comp):
        grids = []
        for _, row in grp_df.iterrows():
            dates = [str(d.date())
                     for d in pd.date_range(row['start'], row['end'], freq='D')]
            found = [grid_mf_data[d][comp]
                     for d in dates if d in grid_mf_data]
            if found:
                grids.append(np.stack(found).mean(axis=0))
        return np.stack(grids).mean(axis=0).astype(np.float32) if grids else None

    chw_uq = _cube(groups['chw'], 'uq')
    chw_vq = _cube(groups['chw'], 'vq')
    non_uq = _cube(groups['non'], 'uq')
    non_vq = _cube(groups['non'], 'vq')
    return chw_uq, chw_vq, non_uq, non_vq


def _get_mf_vectors(ckpt, groups):
    try:
        grid_mf_data = ckpt['grid_mf']['data']
        return _build_mf_vector_means(grid_mf_data, groups)
    except Exception as e:
        print(f'  MF vector build failed: {e}')
        return None, None, None, None


# Welch t-test

def _welch_ttest_numpy(chw_cube, non_cube):
    nlat, nlon = chw_cube.shape[1], chw_cube.shape[2]
    p_map = np.full((nlat, nlon), np.nan, dtype=np.float32)
    for i in range(nlat):
        for j in range(nlon):
            a = chw_cube[:, i, j]; a = a[~np.isnan(a)]
            b = non_cube[:, i, j]; b = b[~np.isnan(b)]
            if len(a) > 1 and len(b) > 1:
                _, p = stats.ttest_ind(a, b, equal_var=False)
                p_map[i, j] = p
    return p_map


def _welch_ttest_jax(chw_cube, non_cube):
    n1 = chw_cube.shape[0]
    n2 = non_cube.shape[0]
    chw_j = jnp.array(chw_cube, dtype=jnp.float32)
    non_j = jnp.array(non_cube, dtype=jnp.float32)
    m1 = jnp.nanmean(chw_j, axis=0)
    m2 = jnp.nanmean(non_j, axis=0)
    v1 = jnp.nanvar(chw_j, axis=0) * (n1 / (n1 - 1))
    v2 = jnp.nanvar(non_j, axis=0) * (n2 / (n2 - 1))
    se = jnp.sqrt(v1 / n1 + v2 / n2)
    se = jnp.where(se == 0, jnp.nan, se)
    t_stat = (m1 - m2) / se
    df = (v1/n1 + v2/n2)**2 / (
        (v1/n1)**2 / (n1 - 1) + (v2/n2)**2 / (n2 - 1)
    )
    t_np  = np.array(t_stat)
    df_np = np.array(df)
    from scipy.stats import t as t_dist
    p_map = 2.0 * t_dist.sf(np.abs(t_np), df=np.where(df_np > 0, df_np, np.nan))
    return p_map.astype(np.float32)


def compute_welch(chw_cube, non_cube):
    if JAX_OK:
        print('    Welch t-test: JAX vectorized (TPU) ...', flush=True)
        try:
            return _welch_ttest_jax(chw_cube, non_cube)
        except Exception as e:
            print(f'    JAX Welch failed ({e}), falling back to NumPy...', flush=True)
    print('    Welch t-test: NumPy (point-wise) ...', flush=True)
    return _welch_ttest_numpy(chw_cube, non_cube)


# bootstrap resampling

def compute_bootstrap_jax(chw_cube, non_cube, n_boot=N_BOOTSTRAP,
                           n_sub=N_CHW, seed=RANDOM_SEED):
    print(f'    Bootstrap (JAX): {n_boot} x subsample {n_sub} from {non_cube.shape[0]} ...', flush=True)
    rng    = np.random.default_rng(seed)
    n_nchw = non_cube.shape[0]
    all_idx = np.array([rng.choice(n_nchw, size=n_sub, replace=False)
                        for _ in range(n_boot)])
    non_j = jnp.array(non_cube, dtype=jnp.float32)
    batch = 200
    boot_means_list = []
    for start in range(0, n_boot, batch):
        end        = min(start + batch, n_boot)
        idx_batch  = all_idx[start:end]
        gathered   = non_j[idx_batch]
        batch_mean = jnp.mean(gathered, axis=1)
        boot_means_list.append(np.array(batch_mean))
        print(f'      batch {start}-{end}: done', flush=True)
    boot_means = np.concatenate(boot_means_list, axis=0)
    boot_grand = boot_means.mean(axis=0)
    chw_mean   = chw_cube.mean(axis=0)
    obs_diff   = np.abs(chw_mean - boot_grand)
    boot_dev   = np.abs(boot_means - boot_grand[None])
    p_boot     = (boot_dev >= obs_diff[None]).mean(axis=0).astype(np.float32)
    return p_boot, boot_grand


def compute_bootstrap_numpy(chw_cube, non_cube, n_boot=N_BOOTSTRAP,
                             n_sub=N_CHW, seed=RANDOM_SEED):
    print(f'    Bootstrap (NumPy): {n_boot} iterations ...', flush=True)
    rng    = np.random.default_rng(seed)
    n_nchw = non_cube.shape[0]
    boot_means = np.empty((n_boot,) + non_cube.shape[1:], dtype=np.float32)
    for k in range(n_boot):
        idx = rng.choice(n_nchw, size=n_sub, replace=False)
        boot_means[k] = np.nanmean(non_cube[idx], axis=0)
        if (k + 1) % 200 == 0:
            print(f'      {k+1}/{n_boot}', flush=True)
    boot_grand = boot_means.mean(axis=0)
    chw_mean   = np.nanmean(chw_cube, axis=0)
    obs_diff   = np.abs(chw_mean - boot_grand)
    boot_dev   = np.abs(boot_means - boot_grand[None])
    p_boot     = (boot_dev >= obs_diff[None]).mean(axis=0).astype(np.float32)
    return p_boot, boot_grand


def compute_bootstrap(chw_cube, non_cube):
    if JAX_OK:
        try:
            return compute_bootstrap_jax(chw_cube, non_cube)
        except Exception as e:
            print(f'    JAX bootstrap failed ({e}), falling back to NumPy...', flush=True)
    return compute_bootstrap_numpy(chw_cube, non_cube)


# full analysis per variable

def run_analysis(param_key, daily_dict, groups):
    print(f'\n  -- {param_key.upper()} --', flush=True)

    print(f'  Building CHW cube ...')
    chw_cube = build_event_cube(param_key, daily_dict, groups['chw'])
    print(f'  Building Non-CHW cube ...')
    non_cube = build_event_cube(param_key, daily_dict, groups['non'])

    if chw_cube is None or non_cube is None:
        print(f'  Skipping {param_key} - cube build failed')
        return None

    print(f'  CHW  cube: {chw_cube.shape}')
    print(f'  NonCHW cube: {non_cube.shape}')

    chw_mean  = np.nanmean(chw_cube, axis=0)
    nchw_mean = np.nanmean(non_cube, axis=0)
    print(f'  chw_mean  range: [{np.nanmin(chw_mean):.4g}, {np.nanmax(chw_mean):.4g}]')
    print(f'  nchw_mean range: [{np.nanmin(nchw_mean):.4g}, {np.nanmax(nchw_mean):.4g}]')

    p_welch   = compute_welch(chw_cube, non_cube)
    sig_welch = p_welch < ALPHA

    p_boot, boot_grand = compute_bootstrap(chw_cube, non_cube)
    sig_boot = p_boot < ALPHA

    print(f'  boot_grand range: [{np.nanmin(boot_grand):.4g}, {np.nanmax(boot_grand):.4g}]')

    sig_combined = sig_welch & sig_boot
    sig_pct      = sig_combined.sum() / sig_combined.size * 100
    print(f'  Significant area (combined): {sig_pct:.1f}%', flush=True)

    diff_mean = chw_mean - boot_grand
    print(f'  diff (chw-boot) range: [{np.nanmin(diff_mean):.4g}, {np.nanmax(diff_mean):.4g}]')

    return {
        'chw_mean'     : chw_mean,
        'nchw_mean'    : nchw_mean,
        'diff_mean'    : diff_mean,
        'boot_grand'   : boot_grand,
        'p_welch'      : p_welch,
        'p_boot'       : p_boot,
        'sig_welch'    : sig_welch,
        'sig_boot'     : sig_boot,
        'sig_combined' : sig_combined,
        'n_chw'        : chw_cube.shape[0],
        'n_nchw'       : non_cube.shape[0],
    }


# shapefile

def load_shapefile():
    world = gpd.read_file(SHP_PATH)
    bgd   = world[world['ADMIN'] == 'Bangladesh']
    nbrs  = world[world['ADMIN'].isin(['India', 'Myanmar'])]
    return bgd, nbrs


# map helpers (shared by both figure types; linewidths/fontsizes scaled ~0.6x)

def _base_map(ax, bgd, nbrs):
    ax.set_facecolor('#d6eaf8')
    if nbrs is not None and not nbrs.empty:
        nbrs.plot(ax=ax, color='#e8f5e9',
                  edgecolor='#2c2c2c', linewidth=0.85, zorder=2)
    if bgd is not None and not bgd.empty:
        bgd.plot(ax=ax, facecolor='none',
                 edgecolor='#111111', linewidth=1.3, zorder=5)
    ax.set_xlim(LON_MIN + 0.2, LON_MAX - 0.2)
    ax.set_ylim(LAT_MIN + 0.2, LAT_MAX - 0.2)


def _geo_labels(ax, fontsize=8.5):
    ax.text(88.4, 23.0, 'I N D I A', fontsize=fontsize,
            fontweight='bold', color='#1a5276', ha='center', zorder=8)
    ax.text(91.0, 25.5, 'I N D I A', fontsize=fontsize,
            fontweight='bold', color='#1a5276', ha='center', zorder=8)
    ax.text(91.7, 23.8, 'I N D I A', fontsize=fontsize,
            fontweight='bold', color='#1a5276', ha='center', zorder=8)
    ax.text(90.3, 21.1, 'BAY OF BENGAL', fontsize=fontsize,
            fontweight='bold', color='#1a5276', ha='center', zorder=8)


def _naturalearth_note(ax, fontsize=5):
    ax.text(0.01, 0.01, 'Base map: Natural Earth (naturalearthdata.com)',
            transform=ax.transAxes, fontsize=fontsize, color='grey',
            va='bottom', ha='left', zorder=10)


def _fmt_contour(val):
    if abs(val) >= 100:
        return f'{int(round(val))}'
    elif abs(val) >= 1:
        return f'{val:.1f}'
    elif abs(val) >= 0.0001:
        return f'{val:.4f}'.rstrip('0').rstrip('.')
    else:
        return f'{val:.2e}'


def _add_wind_quiver(ax, lats, lons, uq, vq, skip=2, alpha=0.85,
                      quiverkey_fontsize=4.5):
    if uq is None or vq is None:
        return None
    lon2d, lat2d = np.meshgrid(lons, lats)
    sl = (slice(None, None, skip), slice(None, None, skip))
    Q = ax.quiver(
        lon2d[sl], lat2d[sl], uq[sl], vq[sl],
        color='#222222', alpha=alpha, zorder=7,
        width=0.0035, headwidth=4, headlength=5, pivot='middle',
    )
    mag = np.sqrt(uq**2 + vq**2)
    ref = np.nanpercentile(mag, 90)
    if not np.isfinite(ref) or ref <= 0:
        ref = 1.0
    # reference arrow kept for scale, numeric value/unit label intentionally
    # omitted (empty string) - only the arrow glyph is shown
    ax.quiverkey(
        Q, X=0.80, Y=1.05, U=ref,
        label='',
        labelpos='E', coordinates='axes',
        fontproperties={'size': quiverkey_fontsize},
    )
    return Q


# FIGURE TYPE A - per-parameter 3-panel bootstrap composite
# used for S6_Fig (T2M), S7_Fig (RH), S8_Fig (CIN), S9_Fig (ET)
# figsize/fonts scaled ~0.6x vs the original script, dpi unchanged (600)

def plot_bootstrap_composite(param_key, res, lats, lons, bgd, nbrs,
                              ckpt=None, groups=None):
    meta = _PARAM_META[param_key]
    print(f'\n  Plotting {meta["fig_file"]} ...', flush=True)

    chw_data  = res['chw_mean']
    nchw_data = res.get('boot_grand', res['nchw_mean'])
    diff_data = chw_data - nchw_data
    sig_mask  = res['sig_combined']

    chw_data  = _mask_to_domain(chw_data,  lats, lons)
    nchw_data = _mask_to_domain(nchw_data, lats, lons)
    diff_data = _mask_to_domain(diff_data, lats, lons)

    LON2D, LAT2D = np.meshgrid(lons, lats)

    chw_uq = chw_vq = non_uq = non_vq = None
    diff_uq = diff_vq = None
    if param_key == 'mf' and ckpt is not None and groups is not None:
        chw_uq, chw_vq, non_uq, non_vq = _get_mf_vectors(ckpt, groups)
        if chw_uq is not None and non_uq is not None:
            # diff-panel arrows show the CHW-HR composite's own flow direction
            diff_uq = chw_uq
            diff_vq = chw_vq
            print('  MF wind vectors: ready (diff-panel arrows = CHW-HR flow direction)', flush=True)

    all_abs  = np.concatenate([chw_data[~np.isnan(chw_data)],
                                nchw_data[~np.isnan(nchw_data)]])
    if all_abs.size == 0:
        print(f'  [{param_key}] all NaN in abs data - skipping figure')
        return
    vmin_abs = np.nanpercentile(all_abs, 2)
    vmax_abs = np.nanpercentile(all_abs, 98)
    abs_cmap = plt.get_cmap(meta['cmap_abs'])
    abs_norm = mcolors.Normalize(vmin=vmin_abs, vmax=vmax_abs)

    diff_valid = diff_data[~np.isnan(diff_data)]
    if diff_valid.size == 0:
        v = 1.0
    else:
        v = max(abs(np.nanpercentile(diff_valid, 2)),
                abs(np.nanpercentile(diff_valid, 98)))
        if v == 0:
            v = 1.0
    diff_cmap = plt.get_cmap(meta['cmap_diff'])
    diff_norm = mcolors.Normalize(vmin=-v, vmax=v)

    # scaled-down figure: (24,9) -> (14.4,5.4), dpi unchanged (600)
    fig = plt.figure(figsize=(14.4, 5.4), facecolor='white', dpi=DPI_PER_PARAM)
    fig.patch.set_facecolor('white')
    gs = gridspec.GridSpec(1, 3, figure=fig,
                           left=0.05, right=0.97,
                           bottom=0.14, top=0.93,
                           hspace=0.0, wspace=0.22)

    PANEL_CFG = [
        (chw_data,  abs_cmap,  abs_norm,  '(a)', False, chw_uq,  chw_vq ),
        (nchw_data, abs_cmap,  abs_norm,  '(b)', False, non_uq,  non_vq ),
        (diff_data, diff_cmap, diff_norm, '(c)', True,  diff_uq, diff_vq),
    ]

    for col_i, (pdata, cmap_use, norm_use,
                subtitle, is_diff, u_vec, v_vec) in enumerate(PANEL_CFG):

        ax = fig.add_subplot(gs[0, col_i])
        _base_map(ax, bgd, nbrs)

        im = ax.pcolormesh(LON2D, LAT2D, pdata,
                           cmap=cmap_use, norm=norm_use,
                           shading='auto', zorder=3, alpha=0.88)

        valid_range = np.nanmax(pdata) - np.nanmin(pdata)
        if valid_range > 0:
            try:
                cs = ax.contour(lons, lats, pdata,
                                levels=6, colors='black',
                                linewidths=0.55, alpha=0.65, zorder=4)
                ax.clabel(cs, inline=True, fontsize=6,
                          fmt=_fmt_contour, inline_spacing=3)
            except Exception:
                pass

        if is_diff:
            sig_lons = LON2D[sig_mask]
            sig_lats = LAT2D[sig_mask]
            if len(sig_lons) > 0:
                step_s = max(1, len(sig_lons) // 600)
                ax.scatter(sig_lons[::step_s], sig_lats[::step_s],
                           color='dimgray', s=2.5, alpha=0.55,
                           marker='.', zorder=6)
            ax.text(0.02, 0.03,
                    f'Dots: p<{ALPHA}  (Welch + Bootstrap)',
                    transform=ax.transAxes, fontsize=6,
                    va='bottom', ha='left',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                              alpha=0.90, edgecolor='#999999', linewidth=0.5),
                    zorder=10)
            cb_label = f'Δ{meta["title"]} ({meta["unit"]})'
        else:
            cb_label = f'{meta["title"]} ({meta["unit"]})'

        if u_vec is not None:
            alpha_q = 0.55 if is_diff else 0.85
            _add_wind_quiver(ax, lats, lons, u_vec, v_vec,
                             skip=2, alpha=alpha_q, quiverkey_fontsize=4.5)

        cb = plt.colorbar(im, ax=ax, shrink=0.87, aspect=25, pad=0.03)
        cb.ax.tick_params(labelsize=8.5)
        cb.set_label(cb_label, rotation=270, labelpad=11, fontsize=11)

        _geo_labels(ax, fontsize=8.5)

        ax.set_title(subtitle, fontsize=12, fontweight='bold',
                     loc='center', pad=5)
        ax.set_xlabel('Longitude (°E)', fontsize=9.5)
        ax.set_ylabel('Latitude (°N)', fontsize=9.5)
        ax.tick_params(labelsize=8.5)
        _naturalearth_note(ax, fontsize=5)

    _save_fig(fig, meta['fig_file'], DPI_PER_PARAM)
    plt.close(fig)


# FIGURE TYPE B - combined 3x3 (VIMD / TCRW / MF)
# this is Fig_6
# figsize/fonts scaled ~0.6x vs the original script, dpi unchanged (400)
# uses the in-memory ckpt/bgd/nbrs - no need to reload from disk

def plot_combined_vimd_tcrw_mf(ckpt, bgd, nbrs, groups):
    print('\n  Plotting Fig_6 (combined VIMD/TCRW/MF) ...', flush=True)

    chw_uq = chw_vq = non_uq = non_vq = None
    diff_uq = diff_vq = None
    if 'grid_mf' in ckpt and groups is not None:
        try:
            grid_mf_data = ckpt['grid_mf']['data']
            chw_uq, chw_vq, non_uq, non_vq = _build_mf_vector_means(
                grid_mf_data, groups)
            # panel (i) arrows show the CHW-HR composite's own flow direction
            # (same vector as panel g), not the vector difference (chw - non).
            # panel (i)'s shading/contours are unchanged and still show the
            # statistically-tested CHW-HR minus Non-CHW-HR difference
            diff_uq = chw_uq
            diff_vq = chw_vq
            print('  MF wind vectors: ready (diff-panel arrows = CHW-HR flow direction)', flush=True)
        except Exception as e:
            print(f'  MF vector build failed: {e}')

    # scaled-down figure: (24,26) -> (14.4,15.6), dpi unchanged (400)
    fig = plt.figure(figsize=(14.4, 15.6), facecolor='white', dpi=DPI_COMBINED)
    fig.patch.set_facecolor('white')

    gs = gridspec.GridSpec(
        3, 3, figure=fig,
        left=0.05, right=0.97,
        bottom=0.05, top=0.96,
        hspace=0.18, wspace=0.22,
    )

    panel_idx = 0

    for row_i, param in enumerate(COMBINED_PARAMS):
        boot_key = f'boot_{param}'
        if boot_key not in ckpt:
            print(f'  {param.upper()} not in checkpoint - skipping row')
            panel_idx += 3
            continue

        res  = ckpt[boot_key]['res']
        lats = ckpt[boot_key]['lats']
        lons = ckpt[boot_key]['lons']
        meta = _COMBINED_META[param]

        chw_data  = _mask_to_domain(res['chw_mean'],  lats, lons)
        nchw_data = _mask_to_domain(
            res.get('boot_grand', res['nchw_mean']), lats, lons)
        diff_data = _mask_to_domain(chw_data - nchw_data, lats, lons)
        sig_mask  = res['sig_combined']

        LON2D, LAT2D = np.meshgrid(lons, lats)

        all_abs = np.concatenate([chw_data[~np.isnan(chw_data)],
                                   nchw_data[~np.isnan(nchw_data)]])
        if all_abs.size == 0:
            panel_idx += 3
            continue
        vmin_abs = np.nanpercentile(all_abs, 2)
        vmax_abs = np.nanpercentile(all_abs, 98)
        abs_cmap = plt.get_cmap(meta['cmap_abs'])
        abs_norm = mcolors.Normalize(vmin=vmin_abs, vmax=vmax_abs)

        diff_valid = diff_data[~np.isnan(diff_data)]
        v = (max(abs(np.nanpercentile(diff_valid, 2)),
                 abs(np.nanpercentile(diff_valid, 98)))
             if diff_valid.size > 0 else 1.0) or 1.0
        diff_cmap = plt.get_cmap(meta['cmap_diff'])
        diff_norm = mcolors.Normalize(vmin=-v, vmax=v)

        if param == 'mf':
            panel_uq = [chw_uq, non_uq, diff_uq]
            panel_vq = [chw_vq, non_vq, diff_vq]
        else:
            panel_uq = [None, None, None]
            panel_vq = [None, None, None]

        PANEL_CFG = [
            (chw_data,  abs_cmap,  abs_norm,  False),
            (nchw_data, abs_cmap,  abs_norm,  False),
            (diff_data, diff_cmap, diff_norm, True),
        ]

        for col_i, (pdata, cmap_use, norm_use, is_diff) in enumerate(PANEL_CFG):
            label = ROW_LABELS[panel_idx]
            ax = fig.add_subplot(gs[row_i, col_i])
            _base_map(ax, bgd, nbrs)

            im = ax.pcolormesh(LON2D, LAT2D, pdata,
                               cmap=cmap_use, norm=norm_use,
                               shading='auto', zorder=3, alpha=0.88)

            valid_range = np.nanmax(pdata) - np.nanmin(pdata)
            if valid_range > 0:
                try:
                    cs = ax.contour(lons, lats, pdata,
                                    levels=6, colors='black',
                                    linewidths=0.55, alpha=0.65, zorder=4)
                    ax.clabel(cs, inline=True, fontsize=6.5,
                              fmt=_fmt_contour, inline_spacing=3)
                except Exception:
                    pass

            if is_diff:
                sig_lons = LON2D[sig_mask]
                sig_lats = LAT2D[sig_mask]
                if len(sig_lons) > 0:
                    step_s = max(1, len(sig_lons) // 600)
                    ax.scatter(sig_lons[::step_s], sig_lats[::step_s],
                               color='dimgray', s=2.5, alpha=0.55,
                               marker='.', zorder=6)
                ax.text(0.02, 0.03,
                        f'Dots: p<{ALPHA}  (Welch + Bootstrap)',
                        transform=ax.transAxes, fontsize=6.5,
                        va='bottom', ha='left',
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                                  alpha=0.90, edgecolor='#999999', linewidth=0.5),
                        zorder=10)
                cb_label = f'Δ{meta["title"]} ({meta["unit"]})'
            else:
                cb_label = f'{meta["title"]} ({meta["unit"]})'

            uq_v = panel_uq[col_i]
            vq_v = panel_vq[col_i]
            if uq_v is not None:
                alpha_q = 0.55 if is_diff else 0.85
                _add_wind_quiver(ax, lats, lons, uq_v, vq_v,
                                 skip=2, alpha=alpha_q, quiverkey_fontsize=4.5)

            cb = plt.colorbar(im, ax=ax, shrink=0.87, aspect=25, pad=0.03)
            cb.ax.tick_params(labelsize=9.5)
            cb.set_label(cb_label, rotation=270, labelpad=11, fontsize=11)

            _geo_labels(ax, fontsize=6.5)

            ax.set_title(label, fontsize=14.5, fontweight='bold',
                         loc='center', pad=5)
            ax.set_xlabel('Longitude (°E)', fontsize=11)
            ax.set_ylabel('Latitude (°N)', fontsize=11)
            ax.tick_params(labelsize=9.5)
            _naturalearth_note(ax, fontsize=4.5)

            panel_idx += 1

    _save_fig(fig, 'Fig_6', DPI_COMBINED)
    plt.close(fig)


# main pipeline

def main(force=False, force_compute=False):
    print('SPATIAL COMPOSITE - Bootstrap Resampling (CHW vs Non-CHW)')
    print('Bangladesh MAM 1991-2024')
    print(f'Method: Welch t-test + Monte Carlo Bootstrap (n={N_BOOTSTRAP}, alpha={ALPHA})')
    print(f'Required outputs: Fig_6, S6_Fig(T2M), S7_Fig(RH), S8_Fig(CIN), S9_Fig(ET)')

    os.makedirs(OUT_DIR, exist_ok=True)
    ckpt = _ckpt_load(force=force)

    if force_compute:
        ckpt = _clear_boot_keys(ckpt)

    # STEP 0: event groups
    print(f'\n[STEP 0] Event groups')
    if not _done(ckpt, 'groups'):
        groups = load_event_groups()
        ckpt   = _ckpt_save(ckpt, 'groups', groups)
    groups = ckpt['groups']

    # STEP 1: shapefile
    print(f'\n[STEP 1] Shapefile')
    if not _done(ckpt, 'shapefile'):
        bgd, nbrs = load_shapefile()
        ckpt = _ckpt_save(ckpt, 'shapefile', {'bgd': bgd, 'nbrs': nbrs})
    bgd  = ckpt['shapefile']['bgd']
    nbrs = ckpt['shapefile']['nbrs']

    # STEP 2: load GRIB grids (CAPE removed, not needed for required outputs)
    grid_loaders = [
        ('grid_cin',  lambda: load_singlelevel_grid('cin',  CIN_FILE,  ['cin'])),
        ('grid_vimd', lambda: load_singlelevel_grid('vimd', VIMD_FILE, ['vimd', 'p71.162'])),
        ('grid_tcrw', lambda: load_singlelevel_grid('tcrw', TCRW_FILE, ['tcrw', 'crwc', 'param228088'])),
        ('grid_t2m',  lambda: load_singlelevel_grid('t2m',  T2M_FILE,  ['2t', 't2m'], k2c=True)),
        ('grid_mf',   load_mf_grid),
        ('grid_rh',   load_rh_grid),
        ('grid_et',   load_et_grid),
    ]

    for step_i, (grid_key, loader_fn) in enumerate(grid_loaders):
        param_upper = grid_key.replace('grid_', '').upper()
        print(f'\n[STEP 2{chr(ord("a")+step_i)}] {param_upper} grid')
        if not _done(ckpt, grid_key):
            result = loader_fn()
            if grid_key == 'grid_mf':
                if len(result) == 5:
                    daily_mag, daily_uq, daily_vq, lats, lons = result
                    if daily_mag is not None:
                        daily = {
                            d: {'mag': daily_mag[d],
                                'uq' : daily_uq.get(d, np.zeros_like(daily_mag[d])),
                                'vq' : daily_vq.get(d, np.zeros_like(daily_mag[d]))}
                            for d in daily_mag
                        }
                        ckpt = _ckpt_save(ckpt, grid_key,
                                          {'data': daily, 'lats': lats, 'lons': lons})
                    else:
                        print(f'  MF returned None - skipping')
                else:
                    print(f'  Unexpected MF return - skipping')
            else:
                if isinstance(result, tuple) and len(result) == 3:
                    daily, lats, lons = result
                else:
                    daily, lats, lons = None, None, None
                if daily is not None:
                    ckpt = _ckpt_save(ckpt, grid_key,
                                      {'data': daily, 'lats': lats, 'lons': lons})
                else:
                    print(f'  {param_upper} returned None - skipping')

    # STEP 3: bootstrap composites (all 7 params, since Fig_6 needs vimd/tcrw/mf)
    for pidx, param in enumerate(ALL_PARAMS):
        boot_key = f'boot_{param}'
        grid_key = f'grid_{param}'
        print(f'\n[STEP 3{chr(ord("a")+pidx)}] Bootstrap composite: {param.upper()}')

        if not _done(ckpt, boot_key):
            if grid_key not in ckpt:
                print(f'  [{grid_key}] not in checkpoint - skipping')
                continue
            daily_dict = ckpt[grid_key]['data']
            lats       = ckpt[grid_key]['lats']
            lons       = ckpt[grid_key]['lons']
            res = run_analysis(param, daily_dict, groups)
            if res is not None:
                ckpt = _ckpt_save(ckpt, boot_key,
                                  {'res': res, 'lats': lats, 'lons': lons})

    # STEP 4: per-parameter figures (only T2M/RH/CIN/ET -> S6/S7/S8/S9)
    print(f'\n[STEP 4] Generating per-parameter figures (PNG + TIFF)')
    groups = ckpt.get('groups')
    for param in SUPP_PARAMS:
        boot_key = f'boot_{param}'
        if boot_key not in ckpt:
            print(f'  {param.upper()} not computed - skipping figure')
            continue
        res  = ckpt[boot_key]['res']
        lats = ckpt[boot_key]['lats']
        lons = ckpt[boot_key]['lons']
        plot_bootstrap_composite(param, res, lats, lons, bgd, nbrs,
                                 ckpt=ckpt, groups=groups)

    # STEP 5: combined VIMD/TCRW/MF figure -> Fig_6
    print(f'\n[STEP 5] Generating combined VIMD/TCRW/MF figure (PNG + TIFF)')
    plot_combined_vimd_tcrw_mf(ckpt, bgd, nbrs, groups)

    print(f'\nALL DONE!  Output -> {OUT_DIR}')
    print('  Fig_6.png / .tiff')
    for param in SUPP_PARAMS:
        print(f'  {_PARAM_META[param]["fig_file"]}.png / .tiff')


# convenience - plot only (checkpoint already complete, regenerate figures)

def plot_only():
    ckpt = _ckpt_load()
    if 'shapefile' not in ckpt:
        print('  Run main() first.')
        return
    bgd    = ckpt['shapefile']['bgd']
    nbrs   = ckpt['shapefile']['nbrs']
    groups = ckpt.get('groups')

    for param in SUPP_PARAMS:
        boot_key = f'boot_{param}'
        if boot_key not in ckpt:
            print(f'  {param.upper()} not in checkpoint - skipping')
            continue
        res  = ckpt[boot_key]['res']
        lats = ckpt[boot_key]['lats']
        lons = ckpt[boot_key]['lons']
        plot_bootstrap_composite(param, res, lats, lons, bgd, nbrs,
                                 ckpt=ckpt, groups=groups)

    plot_combined_vimd_tcrw_mf(ckpt, bgd, nbrs, groups)
    print('\nAll figures regenerated (PNG + TIFF)!', flush=True)


if __name__ == '__main__':
    # if the checkpoint already has everything computed, use plot_only().
    # otherwise run main() to compute + plot everything from scratch.
    plot_only()