import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multicomp import pairwise_tukeyhsd
import warnings

warnings.filterwarnings('ignore')
plt.style.use('default')


#   drive.mount('/content/drive')
DATA_CSV = r'/content/drive/MyDrive/Paper_Revision_Percentile/Data/Merged_Weather_1991_2024_Mar_Apr_May.csv'

# Output folder changed as requested -> Journal_Requirments/Figure_4&Supplementary_12
OUT_DIR  = r'/content/drive/MyDrive/Journal_Requirments/Figure_4&Supplementary_12'
os.makedirs(OUT_DIR, exist_ok=True)

# Main figure output paths (PNG + TIFF)
OUT_PNG  = os.path.join(OUT_DIR, 'Fig_4.png')
OUT_TIFF = os.path.join(OUT_DIR, 'Fig_4.tiff')

# Supplementary figure output paths (PNG + TIFF)
OUT_PNG_SPATIAL  = os.path.join(OUT_DIR, 'S12_Fig.png')
OUT_TIFF_SPATIAL = os.path.join(OUT_DIR, 'S12_Fig.tiff')

# Other (non-figure) outputs kept in the same folder
OUT_TUKEY_CSV = os.path.join(OUT_DIR, 'tukey_hsd_results.csv')
OUT_EVENTS_CSV = os.path.join(OUT_DIR, 'chw_hr_events_with_categories.csv')
OUT_SUMMARY_TXT = os.path.join(OUT_DIR, 'fig10_statistical_summary.txt')

# dpi and TIFF compression settings, used by both figure-saving functions
SAVE_DPI = 400
TIFF_PIL_KWARGS = {'compression': 'tiff_lzw'}  # lossless compression, keeps size manageable


# 1. Load & Prepare Data
def load_and_prepare_data():
    df = pd.read_csv(DATA_CSV)

    # Robust column matching: handle minor naming differences across merged files
    col_map = {}
    for c in df.columns:
        cl = c.strip().lower()
        if cl in ('maxt', 'max_temp', 'tmax', 'maximum temperature', 'max temperature (c)'):
            col_map[c] = 'max_temp'
        elif 'rainfall' in cl or cl in ('rain', 'precip', 'precipitation'):
            col_map[c] = 'rainfall'
        elif cl == 'date':
            col_map[c] = 'Date'
        elif cl == 'station':
            col_map[c] = 'Station'
    df = df.rename(columns=col_map)

    required = ['Station', 'Date', 'max_temp', 'rainfall']
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"Expected columns {required} after renaming, but missing {missing}. "
            f"Actual columns found: {list(df.columns)}. "
            f"Update col_map in load_and_prepare_data() to match your file's headers."
        )

    df['Date'] = pd.to_datetime(df['Date'])

    # Diagnostic: report dtypes and any non-numeric values before coercion,
    # since string-typed temperature/rainfall columns will break >= comparisons.
    for col in ['max_temp', 'rainfall']:
        if df[col].dtype == object:
            print(f"WARNING: column '{col}' loaded as text (object dtype), not numeric.")
            non_numeric = df[col][pd.to_numeric(df[col], errors='coerce').isna() & df[col].notna()]
            if len(non_numeric) > 0:
                print(f"  Sample non-numeric values in '{col}': {non_numeric.unique()[:10]}")
        df[col] = pd.to_numeric(df[col], errors='coerce')

    n_before = len(df)
    df = df.dropna(subset=['max_temp', 'rainfall', 'Date', 'Station'])
    n_after = len(df)
    if n_before != n_after:
        print(f"Dropped {n_before - n_after} rows with non-numeric or missing values "
              f"in max_temp/rainfall/Date/Station.")

    return df


#  2. Identify HW-HR Events (MEAN temp)
def identify_hw_hr_events(df):
    all_events = []
    for station in df['Station'].unique():
        data = df[df['Station'] == station].sort_values('Date').reset_index(drop=True)
        data['above_36'] = data['max_temp'] >= 36

        heatwaves = []
        current_hw = []
        for idx, row in data.iterrows():
            if row['above_36']:
                current_hw.append(idx)
            else:
                if len(current_hw) >= 3:
                    hw_data = data.loc[current_hw]
                    heatwaves.append({
                        'end_date': hw_data['Date'].iloc[-1],
                        'mean_temp': hw_data['max_temp'].mean(),
                        'duration': len(current_hw)
                    })
                current_hw = []
        if len(current_hw) >= 3:
            hw_data = data.loc[current_hw]
            heatwaves.append({
                'end_date': hw_data['Date'].iloc[-1],
                'mean_temp': hw_data['max_temp'].mean(),
                'duration': len(current_hw)
            })

        for hw in heatwaves:
            potential_rain = data[
                (data['Date'] > hw['end_date']) &
                (data['Date'] <= hw['end_date'] + pd.Timedelta(days=7)) &
                (data['rainfall'] >= 44)
                ]
            if not potential_rain.empty:
                first_rain = potential_rain.iloc[0]
                interval = (first_rain['Date'] - hw['end_date']).days
                all_events.append({
                    'station': station,
                    'hw_mean_temp': round(hw['mean_temp'], 2),
                    'time_interval': interval,
                    'year': hw['end_date'].year
                })
    return pd.DataFrame(all_events)


# 3. Spatial vs Temporal Decomposition (Reviewer #1)
def decompose_spatial_temporal(events):
    """
    Separates the pooled (event-level) temperature-interval relationship into:
      (a) Spatial / between-station component: do stations with hotter mean
          heatwaves tend to have shorter mean intervals, across stations?
      (b) Temporal / within-station component: after removing each station's
          own average level (station fixed effect), does temperature still
          predict interval for that station's own events?
    A linear mixed-effects model with station as a random intercept gives the
    within-station ("temporal"/thermodynamic) slope directly. A simple
    between-station regression on station means gives the spatial slope.
    """
    results = {}

    #  (a) Between-station (spatial) regression
    station_means = events.groupby('station').agg(
        mean_temp=('hw_mean_temp', 'mean'),
        mean_interval=('time_interval', 'mean'),
        n_events=('time_interval', 'size')
    ).reset_index()

    if len(station_means) > 2:
        sp_slope, sp_intercept, sp_r, sp_p, sp_se = stats.linregress(
            station_means['mean_temp'], station_means['mean_interval'])
    else:
        sp_slope, sp_r, sp_p = np.nan, np.nan, np.nan

    results['spatial_slope'] = sp_slope
    results['spatial_r'] = sp_r
    results['spatial_p'] = sp_p
    results['n_stations'] = len(station_means)

    #  (b) Within-station (temporal) component via station-demeaning
    # Equivalent to a station fixed-effects regression: remove each station's
    # own mean temperature and mean interval, then regress the residuals.
    events = events.copy()
    events['temp_dev'] = events.groupby('station')['hw_mean_temp'].transform(lambda x: x - x.mean())
    events['interval_dev'] = events.groupby('station')['time_interval'].transform(lambda x: x - x.mean())

    wn_slope, wn_intercept, wn_r, wn_p, wn_se = stats.linregress(
        events['temp_dev'], events['interval_dev'])
    results['within_slope'] = wn_slope
    results['within_r'] = wn_r
    results['within_p'] = wn_p

    # (c) Mixed-effects model: station as random intercept, temperature as fixed slope
    # This is the formal version of (b): it estimates the within-station slope
    # while allowing each station to have its own baseline interval.
    try:
        md = smf.mixedlm("time_interval ~ hw_mean_temp", events, groups=events["station"])
        mdf = md.fit(reml=False)
        results['mixed_slope'] = mdf.params['hw_mean_temp']
        results['mixed_p'] = mdf.pvalues['hw_mean_temp']
        results['mixed_summary'] = mdf.summary()
    except Exception as e:
        results['mixed_slope'] = np.nan
        results['mixed_p'] = np.nan
        results['mixed_summary'] = f"Mixed model failed: {e}"

    return results, station_means, events


#  4. Pooled (event-level) relationship: Pearson + Spearman (Reviewer #2.17)
def pooled_correlation(events):
    """
    Reports both Pearson (parametric, assumes linearity/normality) and
    Spearman (rank-based, no distributional assumption) correlations, since
    the interval variable is a bounded integer (1-7 days) and Pearson/OLS
    assumptions are questionable for this kind of data.
    """
    slope, intercept, pearson_r, pearson_p, se = stats.linregress(
        events['hw_mean_temp'], events['time_interval'])

    spearman_r, spearman_p = stats.spearmanr(events['hw_mean_temp'], events['time_interval'])

    return {
        'slope': slope, 'intercept': intercept,
        'pearson_r': pearson_r, 'pearson_p': pearson_p,
        'spearman_r': spearman_r, 'spearman_p': spearman_p
    }


#  5. Categorical analysis: ANOVA + Kruskal-Wallis + Tukey HSD (Reviewer #2.18/19)
def categorical_analysis(events):
    bins = [36, 36.9, 38.9, 40.9, 45]
    labels = ['36-36.9C', '37-38.9C', '39-40.9C', '>41C']
    events = events.copy()
    events['Temp_Cat'] = pd.cut(events['hw_mean_temp'], bins=bins, labels=labels, include_lowest=True)

    print(f"\nObserved range of heatwave mean maximum temperature: "
          f"{events['hw_mean_temp'].min():.2f} - {events['hw_mean_temp'].max():.2f} C")

    means, stds, counts = [], [], []
    valid_groups = []
    valid_labels = []
    for cat in labels:
        cat_data = events[events['Temp_Cat'] == cat]['time_interval']
        counts.append(len(cat_data))
        if len(cat_data) > 0:
            means.append(cat_data.mean())
            stds.append(cat_data.std())
            valid_groups.append(cat_data.values)
            valid_labels.append(cat)
        else:
            means.append(0)
            stds.append(0)

    # One-way ANOVA (parametric)
    if len(valid_groups) > 1:
        f_stat, p_anova = stats.f_oneway(*valid_groups)
    else:
        f_stat, p_anova = np.nan, np.nan

    # Kruskal-Wallis (non-parametric alternative; does not assume normality,
    # appropriate given the discrete, bounded nature of interval data)
    if len(valid_groups) > 1:
        h_stat, p_kw = stats.kruskal(*valid_groups)
    else:
        h_stat, p_kw = np.nan, np.nan

    # Tukey HSD post-hoc, only meaningful with >=2 groups with data
    tukey_result = None
    if len(valid_groups) > 1:
        all_vals = np.concatenate(valid_groups)
        all_labs = np.concatenate([[lab] * len(g) for lab, g in zip(valid_labels, valid_groups)])
        tukey_result = pairwise_tukeyhsd(endog=all_vals, groups=all_labs, alpha=0.05)

    return {
        'labels': labels, 'means': means, 'stds': stds, 'counts': counts,
        'valid_labels': valid_labels,
        'f_stat': f_stat, 'p_anova': p_anova,
        'h_stat': h_stat, 'p_kw': p_kw,
        'tukey': tukey_result,
        'events_with_cat': events
    }


#  6. Plotting
def create_event_and_anova_plot(events, pooled_stats, cat_results):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6.5), facecolor='white', dpi=SAVE_DPI)
    fig.patch.set_facecolor('white')

    ax1.set_facecolor('white')
    ax1.scatter(events['hw_mean_temp'], events['time_interval'],
                s=80, color='#2E86C1', alpha=0.7, edgecolors='black', linewidth=0.9,
                label='Each event', zorder=3)

    slope = pooled_stats['slope']
    intercept = pooled_stats['intercept']
    x_trend = np.linspace(events['hw_mean_temp'].min(), events['hw_mean_temp'].max(), 100)
    ax1.plot(x_trend, slope * x_trend + intercept, 'r-', linewidth=3.6, label='Trend line', zorder=2)

    ax1.set_xlabel('Heatwave Mean Maximum Temperature (°C)', fontsize=15.5, labelpad=9)
    ax1.set_ylabel('Time Interval to Heavy Rain (days)', fontsize=15.5, labelpad=9)
    ax1.set_title('(a)', fontsize=13, pad=15)
    ax1.set_ylim(0, 8)
    ax1.set_xlim(35.5, 41.5)
    ax1.tick_params(labelsize=12, length=5, width=1.2)
    ax1.grid(True, alpha=0.3, linestyle='--', linewidth=0.9)
    ax1.legend(fontsize=12, loc='lower right', frameon=True, shadow=True,
               edgecolor='black', fancybox=True, framealpha=0.95)

    stat_text = (f"slope={pooled_stats['slope']:.3f} days/°C\n"
                 f"Pearson r={pooled_stats['pearson_r']:.2f}, p={pooled_stats['pearson_p']:.4f} & "
                 f"Spearman ρ={pooled_stats['spearman_r']:.2f}, p={pooled_stats['spearman_p']:.4f}")
    ax1.text(0.02, 0.99, stat_text, transform=ax1.transAxes, fontsize=12, fontweight='bold',
             verticalalignment='top', horizontalalignment='left', family='monospace',
             bbox=dict(boxstyle='round,pad=1.0', facecolor='#90EE90', edgecolor='black',
                       linewidth=1.8, alpha=0.95))

    for spine in ax1.spines.values():
        spine.set_edgecolor('black')
        spine.set_linewidth(1.5)

    ax2.set_facecolor('white')
    labels = cat_results['labels']
    means = cat_results['means']
    stds = cat_results['stds']
    counts = cat_results['counts']

    colors = ['#4169E1', '#FFA500', '#FF6B6B', '#8B0000']
    x_pos = np.arange(len(labels))
    bars = ax2.bar(x_pos, means, yerr=stds, capsize=9, width=0.65,
                   color=colors, edgecolor='black', linewidth=1.7, alpha=0.9,
                   error_kw={'linewidth': 2.4, 'ecolor': 'black'})

    for bar, mean, std, count in zip(bars, means, stds, counts):
        height = bar.get_height()
        if count > 0:
            ax2.text(bar.get_x() + bar.get_width() / 2., height + std + 0.25,
                     f'{mean:.1f} d\n(n={count})', ha='center', va='bottom',
                     fontsize=12, fontweight='bold', linespacing=1.4)
        else:
            ax2.text(bar.get_x() + bar.get_width() / 2., 0.2,
                     'n=0', ha='center', va='bottom',
                     fontsize=12, fontweight='bold', color='black')

    ax2.set_ylabel('Average Time Interval (days)', fontsize=15.5, labelpad=9)
    ax2.set_xlabel('Heatwave Mean Maximum Temperature Category', fontsize=15.5, labelpad=9)
    ax2.set_title('(b)', fontsize=13, pad=15)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(labels, fontsize=11.5)
    ax2.set_ylim(0, 8)
    ax2.tick_params(labelsize=12, length=5, width=1.2)
    ax2.grid(axis='y', alpha=0.3, linestyle='--', linewidth=0.9)

    for spine in ax2.spines.values():
        spine.set_edgecolor('black')
        spine.set_linewidth(1.5)

    anova_text = (f"ANOVA: F={cat_results['f_stat']:.2f}, p={cat_results['p_anova']:.4f}\n"
                  f"Kruskal-Wallis: H={cat_results['h_stat']:.2f}, p={cat_results['p_kw']:.4f}")
    box_color = '#90EE90' if cat_results['p_anova'] < 0.05 else 'lightgray'
    ax2.text(0.98, 0.98, anova_text, transform=ax2.transAxes, fontsize=12, fontweight='bold',
             verticalalignment='top', horizontalalignment='right', family='monospace',
             bbox=dict(boxstyle='round,pad=1.0', facecolor=box_color, edgecolor='black',
                       linewidth=1.8, alpha=0.95))

    plt.tight_layout(pad=1.8)

    # Save PNG version
    plt.savefig(OUT_PNG, dpi=SAVE_DPI, bbox_inches='tight', facecolor='white', edgecolor='none')

    # Save TIFF version with LZW compression (lossless, keeps file size manageable)
    plt.savefig(OUT_TIFF, dpi=SAVE_DPI, bbox_inches='tight', facecolor='white', edgecolor='none',
                format='tiff', pil_kwargs=TIFF_PIL_KWARGS)

    plt.show()
    print(f"PNG figure saved to: {OUT_PNG}")
    print(f"TIFF figure saved to: {OUT_TIFF}")

#  6b. Spatial vs Temporal Supplementary Figure (Reviewer #1)
def create_spatial_temporal_figure(decomp, station_means, events_dev, out_png_path, out_tiff_path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 6), facecolor='white', dpi=SAVE_DPI)
    fig.patch.set_facecolor('white')

    ax1.set_facecolor('white')
    ax1.scatter(station_means['mean_temp'], station_means['mean_interval'],
                s=88, color='#8E44AD', alpha=0.75, edgecolors='black', linewidth=0.9,
                label='Station mean', zorder=3)

    if not np.isnan(decomp['spatial_slope']):
        x_sp = np.linspace(station_means['mean_temp'].min(), station_means['mean_temp'].max(), 100)
        sp_intercept = station_means['mean_interval'].mean() - decomp['spatial_slope'] * station_means['mean_temp'].mean()
        ax1.plot(x_sp, decomp['spatial_slope'] * x_sp + sp_intercept, 'r-', linewidth=2.4,
                 label='Spatial regression', zorder=2)

    ax1.set_xlabel('Station Mean Heatwave Max. Temperature (°C)', fontsize=12, labelpad=7)
    ax1.set_ylabel('Station Mean Transition Interval (days)', fontsize=12, labelpad=7)
    ax1.set_title('(a) Between-Station (Spatial) Relationship', fontsize=13, pad=11)
    ax1.tick_params(labelsize=9, length=3.6, width=0.9)
    ax1.grid(True, alpha=0.3, linestyle='--', linewidth=0.7)
    ax1.legend(fontsize=8.5, loc='upper right', frameon=True, edgecolor='black', framealpha=0.95)

    stat_text_a = (f"slope = {decomp['spatial_slope']:.3f} days/°C\n"
                    f"r = {decomp['spatial_r']:.3f}, p = {decomp['spatial_p']:.4f}")
    ax1.text(0.03, 0.04, stat_text_a, transform=ax1.transAxes, fontsize=11, fontweight='bold',
             verticalalignment='bottom', horizontalalignment='left', family='monospace',
             bbox=dict(boxstyle='round,pad=0.8', facecolor='#E8DAEF', edgecolor='black',
                       linewidth=1.2, alpha=0.95))
    for spine in ax1.spines.values():
        spine.set_edgecolor('black'); spine.set_linewidth(1.2)

    ax2.set_facecolor('white')
    ax2.scatter(events_dev['temp_dev'], events_dev['interval_dev'],
                s=48, color='#16A085', alpha=0.55, edgecolors='black', linewidth=0.6,
                label='Event deviation', zorder=3)

    if not np.isnan(decomp['within_slope']):
        x_wn = np.linspace(events_dev['temp_dev'].min(), events_dev['temp_dev'].max(), 100)
        ax2.plot(x_wn, decomp['within_slope'] * x_wn, 'r-', linewidth=2.4,
                 label='Temporal regression', zorder=2)

    ax2.axhline(0, color='grey', linewidth=0.6, linestyle=':')
    ax2.axvline(0, color='grey', linewidth=0.6, linestyle=':')
    ax2.set_xlabel('Temperature Deviation from Station Mean (°C)', fontsize=12, labelpad=7)
    ax2.set_ylabel('Interval Deviation from Station Mean (days)', fontsize=12, labelpad=7)
    ax2.set_title('(b) Within-Station (Temporal) Relationship', fontsize=13, pad=11)
    ax2.tick_params(labelsize=9, length=3.6, width=0.9)
    ax2.grid(True, alpha=0.3, linestyle='--', linewidth=0.7)
    ax2.legend(fontsize=8.5, loc='lower right', frameon=True, edgecolor='black', framealpha=0.95)

    stat_text_b = (f"slope = {decomp['within_slope']:.3f} days/°C\n"
                    f"r = {decomp['within_r']:.3f}, p = {decomp['within_p']:.4f}\n"
                    f"Mixed-model slope = {decomp['mixed_slope']:.3f}, p = {decomp['mixed_p']:.4f}")
    ax2.text(0.99, 0.99, stat_text_b, transform=ax2.transAxes, fontsize=9.5, fontweight='bold',
             verticalalignment='top', horizontalalignment='right', family='monospace',
             bbox=dict(boxstyle='round,pad=0.8', facecolor='#D1F2EB', edgecolor='black',
                       linewidth=1.2, alpha=0.95))
    for spine in ax2.spines.values():
        spine.set_edgecolor('black'); spine.set_linewidth(1.2)

    plt.tight_layout(pad=1.8)

    # Save PNG version
    plt.savefig(out_png_path, dpi=SAVE_DPI, bbox_inches='tight', facecolor='white', edgecolor='none')

    # Save TIFF version with LZW compression (lossless, keeps file size manageable)
    plt.savefig(out_tiff_path, dpi=SAVE_DPI, bbox_inches='tight', facecolor='white', edgecolor='none',
                format='tiff', pil_kwargs=TIFF_PIL_KWARGS)

    plt.show()
    print(f"PNG spatial vs temporal supplementary figure saved to: {out_png_path}")
    print(f"TIFF spatial vs temporal supplementary figure saved to: {out_tiff_path}")


#  7. Main
def main():
    print("Loading data...")
    df = load_and_prepare_data()
    print(f"Loaded {len(df)} records")

    print("Identifying HW -> HR events (using MEAN temperature)...")
    events = identify_hw_hr_events(df)
    print(f"Found {len(events)} valid events")

    if len(events) == 0:
        print("No events found! Check thresholds.")
        return

    print("\n" + "=" * 80)
    print("REVIEWER #1: SPATIAL vs TEMPORAL DECOMPOSITION")
    print("=" * 80)
    decomp, station_means, events_dev = decompose_spatial_temporal(events)
    print(f"Number of stations contributing events: {decomp['n_stations']}")
    print(f"Spatial (between-station) slope: {decomp['spatial_slope']:.3f} days/°C, "
          f"r={decomp['spatial_r']:.3f}, p={decomp['spatial_p']:.4f}")
    print(f"Within-station (temporal, demeaned OLS) slope: {decomp['within_slope']:.3f} days/°C, "
          f"r={decomp['within_r']:.3f}, p={decomp['within_p']:.4f}")
    print(f"Mixed-effects model (random intercept per station) slope: "
          f"{decomp['mixed_slope']:.3f} days/°C, p={decomp['mixed_p']:.4f}")

    print("\nCreating spatial vs temporal supplementary figure...")
    create_spatial_temporal_figure(decomp, station_means, events_dev, OUT_PNG_SPATIAL, OUT_TIFF_SPATIAL)

    print("\n" + "=" * 80)
    print("REVIEWER #2.17: PEARSON vs SPEARMAN (POOLED EVENT-LEVEL)")
    print("=" * 80)
    pooled_stats = pooled_correlation(events)
    print(f"Pearson:  r={pooled_stats['pearson_r']:.3f}, p={pooled_stats['pearson_p']:.4f}")
    print(f"Spearman: rho={pooled_stats['spearman_r']:.3f}, p={pooled_stats['spearman_p']:.4f}")

    print("\n" + "=" * 80)
    print("REVIEWER #2.18 & #2.19: CATEGORICAL ANALYSIS, ANOVA, KRUSKAL-WALLIS, TUKEY HSD")
    print("=" * 80)
    cat_results = categorical_analysis(events)
    for lab, m, s, n in zip(cat_results['labels'], cat_results['means'],
                             cat_results['stds'], cat_results['counts']):
        print(f"  {lab}: mean={m:.2f} d, sd={s:.2f}, n={n}")
    print(f"ANOVA: F={cat_results['f_stat']:.2f}, p={cat_results['p_anova']:.4f}")
    print(f"Kruskal-Wallis: H={cat_results['h_stat']:.2f}, p={cat_results['p_kw']:.4f}")
    if cat_results['tukey'] is not None:
        print("\nTukey HSD pairwise comparisons:")
        print(cat_results['tukey'])

    print("\nCreating combined plot...")
    create_event_and_anova_plot(events, pooled_stats, cat_results)

    #  Save all outputs to Drive so nothing has to be copied by hand
    if cat_results['tukey'] is not None:
        tukey_df = pd.DataFrame(
            cat_results['tukey']._results_table.data[1:],
            columns=cat_results['tukey']._results_table.data[0]
        )
        tukey_df.to_csv(OUT_TUKEY_CSV, index=False)
        print(f"Tukey HSD table saved to: {OUT_TUKEY_CSV}")

    cat_results['events_with_cat'].to_csv(OUT_EVENTS_CSV, index=False)
    print(f"Event-level data with temperature categories saved to: {OUT_EVENTS_CSV}")

    with open(OUT_SUMMARY_TXT, 'w') as f:
        f.write("FIG 10 / SECTION 3.4 STATISTICAL SUMMARY\n")
        f.write("=" * 80 + "\n\n")
        f.write("1. SPATIAL vs TEMPORAL DECOMPOSITION (Reviewer #1)\n")
        f.write(f"   Stations contributing events: {decomp['n_stations']}\n")
        f.write(f"   Spatial (between-station) slope: {decomp['spatial_slope']:.3f} days/C, "
                f"r={decomp['spatial_r']:.3f}, p={decomp['spatial_p']:.4f}\n")
        f.write(f"   Within-station (temporal) slope: {decomp['within_slope']:.3f} days/C, "
                f"r={decomp['within_r']:.3f}, p={decomp['within_p']:.4f}\n")
        f.write(f"   Mixed-effects model slope (random intercept per station): "
                f"{decomp['mixed_slope']:.3f} days/C, p={decomp['mixed_p']:.4f}\n\n")
        f.write("2. PEARSON vs SPEARMAN, POOLED EVENT-LEVEL (Reviewer #2.17)\n")
        f.write(f"   Pearson:  r={pooled_stats['pearson_r']:.3f}, p={pooled_stats['pearson_p']:.4f}\n")
        f.write(f"   Spearman: rho={pooled_stats['spearman_r']:.3f}, p={pooled_stats['spearman_p']:.4f}\n\n")
        f.write("3. CATEGORICAL ANALYSIS (Reviewer #2.18 & #2.19)\n")
        f.write(f"   Observed range of heatwave mean max temperature: "
                f"{events['hw_mean_temp'].min():.2f} - {events['hw_mean_temp'].max():.2f} C\n")
        for lab, m, s, n in zip(cat_results['labels'], cat_results['means'],
                                 cat_results['stds'], cat_results['counts']):
            f.write(f"   {lab}: mean={m:.2f} d, sd={s:.2f}, n={n}\n")
        f.write(f"   ANOVA: F={cat_results['f_stat']:.2f}, p={cat_results['p_anova']:.4f}\n")
        f.write(f"   Kruskal-Wallis: H={cat_results['h_stat']:.2f}, p={cat_results['p_kw']:.4f}\n\n")
        if cat_results['tukey'] is not None:
            f.write("   Tukey HSD pairwise comparisons:\n")
            f.write(str(cat_results['tukey']) + "\n")
    print(f"Full statistical summary saved to: {OUT_SUMMARY_TXT}")

    print("\n" + "=" * 80)
    print("FINAL SUMMARY")
    print("=" * 80)
    print(f"Total Events: {len(events)}")
    print(f"Pooled slope: {pooled_stats['slope']:.3f} days/°C "
          f"(Pearson p={pooled_stats['pearson_p']:.4f}, Spearman p={pooled_stats['spearman_p']:.4f})")
    print(f"Spatial slope: {decomp['spatial_slope']:.3f} days/°C (p={decomp['spatial_p']:.4f})")
    print(f"Within-station slope: {decomp['within_slope']:.3f} days/°C (p={decomp['within_p']:.4f})")
    print(f"ANOVA: F={cat_results['f_stat']:.2f}, p={cat_results['p_anova']:.4f}; "
          f"Kruskal-Wallis: H={cat_results['h_stat']:.2f}, p={cat_results['p_kw']:.4f}")
    print("=" * 80)


if __name__ == "__main__":
    main()