
import os
import pickle
import warnings
from datetime import timedelta

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')
plt.rcParams.update({'font.family': 'DejaVu Sans'})

if not os.path.exists('/content/drive/MyDrive'):
    from google.colab import drive
    drive.mount('/content/drive')

# ---------------- settings ----------------
BASE_DIR = '/content/drive/MyDrive/Revision-2'
DATA_CSV = os.path.join(BASE_DIR, 'Merged_Weather_1991_2024_Mar_Apr_May.csv')
OUT_DIR = os.path.join(BASE_DIR, 'output')
CKPT = os.path.join(OUT_DIR, 'checkpoints', 'era5_station_daily.pkl')
os.makedirs(OUT_DIR, exist_ok=True)

MISSING_PLACEHOLDERS = ["***", "**", "*", "", " ", "NA", "N/A", "na", "n/a"]
TEMP_THRESHOLD = 36
RAIN_THRESHOLD = 44
MAX_INTERVAL = 7
MIN_HW_DURATION = 3

COMPOSITE_DAYS_BEFORE = 3
COMPOSITE_DAYS_AFTER = 10
MAM_MONTHS = (3, 4, 5)
N_BOOTSTRAP = 2000
RANDOM_SEED = 42
DPI = 400
MIN_EVENTS_PER_TYPE = 5


# ---------------- save helper (PNG + TIFF together) ----------------
def _save_fig(fig, name):
    png = os.path.join(OUT_DIR, f'{name}.png')
    tiff = os.path.join(OUT_DIR, f'{name}.tiff')
    fig.savefig(png, dpi=DPI, bbox_inches='tight', facecolor='white')
    fig.savefig(tiff, dpi=DPI, bbox_inches='tight', facecolor='white',
                format='tiff', pil_kwargs={'compression': 'tiff_lzw'})
    print('Saved:', png, '\nSaved:', tiff)


# ---------------- BMD events ----------------
def load_bmd_data():
    df = pd.read_csv(DATA_CSV)
    df.columns = df.columns.str.strip()
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.rename(columns={
        'MaxT': 'max_temp', 'Rainfall (mm)': 'rainfall', 'Rainfall': 'rainfall',
        'MinT': 'min_temp', 'Humidity (%)': 'humidity', 'Humidity': 'humidity',
    })
    for col in ['max_temp', 'min_temp', 'rainfall', 'humidity']:
        if col in df.columns:
            df[col] = df[col].replace(MISSING_PLACEHOLDERS, np.nan)
            df[col] = pd.to_numeric(df[col], errors='coerce')
    df['Year'] = df['Date'].dt.year
    return df


def identify_heatwaves(sd, temp_threshold=TEMP_THRESHOLD, min_duration=MIN_HW_DURATION):
    sd = sd.sort_values('Date')
    above = sd['max_temp'] >= temp_threshold
    heatwaves, current = [], []

    def _close(cur):
        hw = sd.loc[cur]
        heatwaves.append({'start_date': hw['Date'].iloc[0], 'end_date': hw['Date'].iloc[-1],
                          'duration': len(cur), 'max_temp': hw['max_temp'].max(),
                          'dates': list(hw['Date'])})

    for idx, is_above in zip(sd.index, above):
        if is_above:
            current.append(idx)
        else:
            if len(current) >= min_duration:
                _close(current)
            current = []
    if len(current) >= min_duration:
        _close(current)
    return heatwaves


def find_chwhr_events(df, station):
    sd = df[df['Station'] == station].copy().sort_values('Date')
    heatwaves = identify_heatwaves(sd)
    heavy = sd[sd['rainfall'] >= RAIN_THRESHOLD]
    events = []
    for hw in heatwaves:
        hw_end = hw['end_date']
        pot = heavy[(heavy['Date'] > hw_end) &
                    (heavy['Date'] <= hw_end + timedelta(days=MAX_INTERVAL))]
        if not pot.empty:
            first = pot.iloc[0]
            interval = (first['Date'] - hw_end).days
            if interval == 0:
                continue
            events.append({'station': station, 'hw_start': hw['start_date'], 'hw_end': hw_end,
                           'rain_date': first['Date'], 'rainfall': first['rainfall'],
                           'time_interval': interval})
    return events, heatwaves


def build_bmd_events(df):
    all_events, all_hw = [], []
    for station in df['Station'].unique():
        ev, hw = find_chwhr_events(df, station)
        all_events.extend(ev)
        for h in hw:
            h2 = dict(h)
            h2['station'] = station
            all_hw.append(h2)
    return pd.DataFrame(all_events), pd.DataFrame(all_hw)


def classify_interval(ti):
    if pd.isna(ti):
        return np.nan
    if 1 <= ti <= 2:
        return 'STE'
    if 3 <= ti <= 4:
        return 'MTE'
    if 5 <= ti <= 7:
        return 'LTE'
    return np.nan


# ---------------- composite building ----------------
def _event_trace(lookup, station, anchor, before=COMPOSITE_DAYS_BEFORE, after=COMPOSITE_DAYS_AFTER):
    lags = np.arange(-before, after + 1)
    vals = np.full(lags.shape, np.nan, dtype=np.float64)
    for i, lag in enumerate(lags):
        vals[i] = lookup.get((station, anchor + timedelta(days=int(lag))), np.nan)
    return lags, vals


def build_chwhr_composite(events, lookup):
    traces = []
    for _, r in events.iterrows():
        lags, v = _event_trace(lookup, r['station'], r['hw_end'])
        traces.append(v)
    return lags, np.array(traces)


def build_nonevent_composite(events, hw, lookup):
    chwhr_keys = set(zip(events['station'], events['hw_end']))
    traces = []
    for _, r in hw.iterrows():
        if (r['station'], r['end_date']) in chwhr_keys:
            continue
        lags, v = _event_trace(lookup, r['station'], r['end_date'])
        traces.append(v)
    return lags, np.array(traces)


def build_random_null_composite(events, era5_df, lookup, seed=RANDOM_SEED):
    rng = np.random.default_rng(seed)
    d = era5_df[era5_df['Date'].dt.month.isin(MAM_MONTHS)]
    pools = {s: sub['Date'].values for s, sub in d.groupby('station')}
    sampled = rng.choice(events['station'].values, size=len(events), replace=True)
    traces = []
    for st in sampled:
        pool = pools.get(st)
        if pool is None or len(pool) == 0:
            continue
        anchor = pd.Timestamp(rng.choice(pool))
        lags, v = _event_trace(lookup, st, anchor)
        traces.append(v)
    return lags, np.array(traces)


def bootstrap_composite_mean_ci(traces, n_boot=N_BOOTSTRAP, seed=RANDOM_SEED, chunk=200):
    n_ev, n_lag = traces.shape
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_ev, size=(n_boot, n_ev))
    boot_means = np.empty((n_boot, n_lag))
    for s in range(0, n_boot, chunk):
        boot_means[s:s + chunk] = np.nanmean(traces[idx[s:s + chunk]], axis=1)
    mean = np.nanmean(traces, axis=0)
    lo = np.nanpercentile(boot_means, 2.5, axis=0)
    hi = np.nanpercentile(boot_means, 97.5, axis=0)
    return mean, lo, hi


def composite_peak_lag(lags, mean_trace):
    trace = np.where(lags >= 0, mean_trace, -np.inf)   # post-heatwave side only
    return int(lags[np.nanargmax(trace)])


# ---------------- load data ----------------
if not os.path.exists(CKPT):
    raise FileNotFoundError(
        'ERA5 checkpoint not found: %s\nRun the main validation script once '
        '(main(force_extract=True)) to create it.' % CKPT)

with open(CKPT, 'rb') as f:
    era5_df = pickle.load(f)
era5_df['Date'] = pd.to_datetime(era5_df['Date'])
lookup = era5_df.set_index(['station', 'Date'])['era5_tp_mm']

bmd_df = load_bmd_data()
bmd_events, bmd_hw = build_bmd_events(bmd_df)
bmd_events['event_type'] = bmd_events['time_interval'].apply(classify_interval)
print('Heatwaves: %d | CHW-HR events: %d' % (len(bmd_hw), len(bmd_events)))


# ============================================================================
# PLOT (a): CHW-HR vs non-CHW-HR vs random-date null
# ============================================================================
lags, tr_chwhr = build_chwhr_composite(bmd_events, lookup)
_, tr_non = build_nonevent_composite(bmd_events, bmd_hw, lookup)
_, tr_rand = build_random_null_composite(bmd_events, era5_df, lookup)

groups = {
    'chwhr': (tr_chwhr, '#1f77b4', 'CHW-HR heatwave end (n=%d)' % len(tr_chwhr)),
    'nonevent': (tr_non, '#7f7f7f', 'non-CHW-HR heatwave end (n=%d)' % len(tr_non)),
    'random': (tr_rand, '#d62728', 'random MAM date - null (n=%d)' % len(tr_rand)),
}
stats_out = {k: bootstrap_composite_mean_ci(v[0]) for k, v in groups.items()}

# save the plotted numbers
pd.DataFrame({
    'lag_day': lags,
    **{'%s_%s' % (k, nm): arr for k, (m, lo, hi) in stats_out.items()
       for nm, arr in (('mean', m), ('lo', lo), ('hi', hi))},
}).to_csv(os.path.join(OUT_DIR, 'E3_composite_plot_a_data.csv'), index=False)

fig_a, ax = plt.subplots(figsize=(6.8, 4.8), facecolor='white')
for k, (traces, color, label) in groups.items():
    m, lo, hi = stats_out[k]
    ax.plot(lags, m, color=color, linewidth=1.8, label=label)
    ax.fill_between(lags, lo, hi, color=color, alpha=0.18, linewidth=0)
ax.axvline(0, color='black', linewidth=0.9, linestyle=':')
ax.set_xlabel('Days relative to heatwave end (day 0)', fontsize=10)
ax.set_ylabel('ERA5 tp (mm), composite mean', fontsize=10)
ax.legend(fontsize=7.5, loc='upper right')

plt.tight_layout()
_save_fig(fig_a, 'S_Fig_ERA5_Composite_plot_a')
plt.show()


# ============================================================================
# PLOT (b): STE / MTE / LTE sub-type composites
# ============================================================================
COLORS = {'STE': '#2ca02c', 'MTE': '#ff7f0e', 'LTE': '#9467bd'}
results = {}
for etype in ['STE', 'MTE', 'LTE']:
    sub = bmd_events[bmd_events['event_type'] == etype]
    if len(sub) < MIN_EVENTS_PER_TYPE:
        print('%s: too few events (%d), skipped' % (etype, len(sub)))
        continue
    lags_b, traces = build_chwhr_composite(sub, lookup)
    mean, lo, hi = bootstrap_composite_mean_ci(traces)
    peak = composite_peak_lag(lags_b, mean)
    results[etype] = {'lags': lags_b, 'mean': mean, 'lo': lo, 'hi': hi,
                      'n': len(traces), 'peak': peak}
    print('%s (n=%d): peak at day +%d (mean tp = %.2f mm)' % (
        etype, len(traces), peak, mean[lags_b == peak][0]))

ordering = None
if len(results) == 3:
    ordering = results['STE']['peak'] <= results['MTE']['peak'] <= results['LTE']['peak']
    print('STE <= MTE <= LTE peak-lag ordering holds:', ordering)

for etype, r in results.items():
    pd.DataFrame({'lag_day': r['lags'], 'mean_tp': r['mean'], 'lo': r['lo'], 'hi': r['hi']}
                 ).to_csv(os.path.join(OUT_DIR, 'E4_composite_%s.csv' % etype), index=False)

fig_b, ax = plt.subplots(figsize=(6.8, 4.8), facecolor='white')
for etype, color in COLORS.items():
    r = results.get(etype)
    if r is None:
        continue
    ax.plot(r['lags'], r['mean'], color=color, linewidth=1.8,
            label='%s (n=%d, peak +%dd)' % (etype, r['n'], r['peak']))
    ax.fill_between(r['lags'], r['lo'], r['hi'], color=color, alpha=0.15, linewidth=0)
ax.axvline(0, color='black', linewidth=0.9, linestyle=':')
ax.set_xlabel('Days relative to heatwave end (day 0)', fontsize=10)
ax.set_ylabel('ERA5 tp (mm), composite mean', fontsize=10)
if results:
    ax.legend(fontsize=8, loc='upper right')

plt.tight_layout()
_save_fig(fig_b, 'S_Fig_ERA5_Composite_plot_b')
plt.show()