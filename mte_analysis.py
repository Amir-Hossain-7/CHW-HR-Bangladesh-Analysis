# FIG 9 - MTE Analysis
# Map style: Natural Earth (public domain, https://www.naturalearthdata.com)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import geopandas as gpd
from datetime import datetime, timedelta
import seaborn as sns
from scipy import stats
from scipy.stats import gaussian_kde
import warnings
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.patches as patches
import matplotlib.ticker as ticker
from adjustText import adjust_text
from collections import Counter
import os

warnings.filterwarnings('ignore')
plt.style.use('default')

# paths
DATA_CSV = r'/content/drive/MyDrive/Paper_Revision_Percentile/Data/Merged_Weather_1991_2024_Mar_Apr_May.csv'
NE_SHP   = r'/content/drive/MyDrive/Paper_Revision_Percentile/Data/ne_10m_admin_0_countries_bdg.shp'
OUT_DIR  = r'/content/drive/MyDrive/Journal_Requirments/Supplementary_10_11'

# missing-value placeholders
MISSING_PLACEHOLDERS = ["***", "**", "*", "", " ", "NA", "N/A", "na", "n/a"]

# fixed thresholds
TEMP_THRESHOLD = 36   # C  (Tmax >= 36 for >= 3 consecutive days -> heatwave)
RAIN_THRESHOLD = 44   # mm (rainfall >= 44 mm -> heavy rain)


# data loading
def load_data():
    """Load and prepare the weather data."""
    df = pd.read_csv(DATA_CSV)
    df.columns = df.columns.str.strip()
    df['Date']  = pd.to_datetime(df['Date'])
    df['Year']  = df['Date'].dt.year
    df['Month'] = df['Date'].dt.month
    df['Day']   = df['Date'].dt.day

    df = df.rename(columns={
        'MaxT':          'max_temp',
        'Rainfall (mm)': 'rainfall',
        'Rainfall':      'rainfall',
        'MinT':          'min_temp',
        'Humidity (%)':  'humidity',
        'Humidity':      'humidity',
    })

    # replace missing-value placeholders and convert to numeric
    for col in ['max_temp', 'min_temp', 'rainfall', 'humidity']:
        if col in df.columns:
            df[col] = df[col].replace(MISSING_PLACEHOLDERS, np.nan)
            df[col] = pd.to_numeric(df[col], errors='coerce')

    return df


# heatwave identification
def identify_heatwaves(df, station, temp_threshold=TEMP_THRESHOLD, min_duration=3):
    """
    Identify heatwave events for a station.
    A heatwave day is any day where Tmax >= temp_threshold, persisting
    for at least min_duration consecutive days.
    """
    station_data = df[df['Station'] == station].copy().sort_values('Date')
    station_data['above_threshold'] = station_data['max_temp'] >= temp_threshold

    heatwaves  = []
    current_hw = []

    for idx, row in station_data.iterrows():
        if row['above_threshold']:
            current_hw.append(idx)
        else:
            if len(current_hw) >= min_duration:
                hw_data = station_data.loc[current_hw]
                heatwaves.append({
                    'start_date': hw_data['Date'].iloc[0],
                    'end_date':   hw_data['Date'].iloc[-1],
                    'duration':   len(current_hw),
                    'max_temp':   hw_data['max_temp'].max(),
                    'indices':    current_hw,
                })
            current_hw = []

    if len(current_hw) >= min_duration:
        hw_data = station_data.loc[current_hw]
        heatwaves.append({
            'start_date': hw_data['Date'].iloc[0],
            'end_date':   hw_data['Date'].iloc[-1],
            'duration':   len(current_hw),
            'max_temp':   hw_data['max_temp'].max(),
            'indices':    current_hw,
        })

    return heatwaves, station_data


# heavy rain identification
def identify_heavy_rain(station_data, rain_threshold=RAIN_THRESHOLD):
    """Identify heavy-rainfall days (rainfall >= rain_threshold mm)."""
    return station_data[station_data['rainfall'] >= rain_threshold].copy()


# consecutive HW -> HR events
def find_consecutive_hw_hr_events(df, station, max_interval=7):
    """Find consecutive heatwave-heavy rain events within max_interval days."""
    heatwaves, station_data = identify_heatwaves(df, station)
    heavy_rain_days         = identify_heavy_rain(station_data)

    consecutive_events = []

    for hw in heatwaves:
        hw_end_date    = hw['end_date']
        potential_rain = heavy_rain_days[
            (heavy_rain_days['Date'] >  hw_end_date) &
            (heavy_rain_days['Date'] <= hw_end_date + timedelta(days=max_interval))
        ]

        if not potential_rain.empty:
            first_rain    = potential_rain.iloc[0]
            time_interval = (first_rain['Date'] - hw_end_date).days

            consecutive_events.append({
                'station':       station,
                'hw_start':      hw['start_date'],
                'hw_end':        hw_end_date,
                'hw_duration':   hw['duration'],
                'hw_max_temp':   hw['max_temp'],
                'rain_date':     first_rain['Date'],
                'rainfall':      first_rain['rainfall'],
                'time_interval': time_interval,
                'year':          hw['start_date'].year,
            })

    return consecutive_events


# event classification (STE / MTE / LTE)
def classify_events_by_interval(events):
    """Classify events: STE 1-2 days, MTE 3-4 days, LTE 5-7 days."""
    classified_events = []
    for event in events:
        interval = event['time_interval']
        if 1 <= interval <= 2:
            event_type = 'STE'
        elif 3 <= interval <= 4:
            event_type = 'MTE'
        elif 5 <= interval <= 7:
            event_type = 'LTE'
        else:
            continue
        event['event_type'] = event_type
        classified_events.append(event)
    return classified_events


# 5-year centred moving windows
def calculate_5year_windows(classified_events, start_year=1991, end_year=2024):
    """Calculate 5-year moving windows with CENTRED alignment."""
    windows = []

    for window_start in range(start_year, end_year - 4 + 1):
        window_end    = window_start + 4
        window_center = window_start + 2

        window_events = [e for e in classified_events
                         if window_start <= e['year'] <= window_end]

        if window_events:
            ste_count   = sum(1 for e in window_events if e['event_type'] == 'STE')
            mte_count   = sum(1 for e in window_events if e['event_type'] == 'MTE')
            lte_count   = sum(1 for e in window_events if e['event_type'] == 'LTE')
            total_count = len(window_events)

            avg_interval = np.mean([e['time_interval'] for e in window_events])

            windows.append({
                'window_start':   window_start,
                'window_end':     window_end,
                'window_center':  window_center,
                'ste_proportion': ste_count / total_count if total_count > 0 else 0,
                'mte_proportion': mte_count / total_count if total_count > 0 else 0,
                'lte_proportion': lte_count / total_count if total_count > 0 else 0,
                'avg_interval':   avg_interval,
                'total_events':   total_count,
            })

    return windows


# station-level MTE statistics
def calculate_station_mte_statistics(df):
    """Calculate MTE/STE/LTE statistics and trends for each station."""
    stations      = df['Station'].unique()
    station_stats = []
    all_events    = []

    for station in stations:
        events            = find_consecutive_hw_hr_events(df, station)
        classified_events = classify_events_by_interval(events)
        all_events.extend(classified_events)

        if classified_events:
            ste_count   = sum(1 for e in classified_events if e['event_type'] == 'STE')
            mte_count   = sum(1 for e in classified_events if e['event_type'] == 'MTE')
            lte_count   = sum(1 for e in classified_events if e['event_type'] == 'LTE')
            total_count = len(classified_events)

            ste_proportion = ste_count / total_count if total_count > 0 else 0
            mte_proportion = mte_count / total_count if total_count > 0 else 0
            lte_proportion = lte_count / total_count if total_count > 0 else 0

            windows = calculate_5year_windows(classified_events)

            if len(windows) > 1:
                window_years    = [w['window_center']  for w in windows]
                mte_proportions = [w['mte_proportion'] for w in windows]
                avg_intervals   = [w['avg_interval']   for w in windows]

                slope, intercept, r_value, p_value, std_err = stats.linregress(
                    window_years, mte_proportions)
                mte_trend_per_decade = slope * 10
                trend_significant    = p_value < 0.05

                interval_slope, _, _, _, _ = stats.linregress(window_years, avg_intervals)
                interval_trend = interval_slope

                avg_interval = np.mean([e['time_interval'] for e in classified_events])
            else:
                mte_trend_per_decade = 0
                trend_significant    = False
                p_value              = 1.0
                interval_trend       = 0
                avg_interval         = (np.mean([e['time_interval'] for e in classified_events])
                                        if classified_events else 0)

            station_stats.append({
                'station':             station,
                'ste_proportion':      ste_proportion,
                'mte_proportion':      mte_proportion,
                'lte_proportion':      lte_proportion,
                'total_events':        total_count,
                'mte_trend_per_decade': mte_trend_per_decade,
                'trend_p_value':       p_value,
                'trend_significant':   trend_significant,
                'avg_interval':        avg_interval,
                'interval_trend':      interval_trend,
            })

    return station_stats, all_events


# map helpers - Natural Earth (CC0 / public domain)
def load_natural_earth_map():
    """
    Load Bangladesh + neighbour boundaries from the Natural Earth shapefile.
    Falls back gracefully if the file is not found.

    Caption note: Base map data from Natural Earth (public domain,
    https://www.naturalearthdata.com).
    """
    try:
        world      = gpd.read_file(NE_SHP)
        bangladesh = world[world['ADMIN'] == 'Bangladesh']
        neighbours = world[world['ADMIN'].isin(['India', 'Myanmar'])]
        return bangladesh, neighbours
    except Exception as e:
        print(f"  Could not load Natural Earth shapefile: {e}")
        return None, None


def get_station_coordinates():
    """Longitude / latitude for all BMD stations."""
    return {
        'Barisal':    (90.33, 22.75),
        'Bhola':      (90.65, 22.68),
        'Bogra':      (89.37, 24.85),
        'Chandpur':   (90.70, 23.27),
        'Comilla':    (91.18, 23.43),
        'Cox_Bazar':  (91.93, 21.43),
        'Dhaka':      (90.38, 23.77),
        'Dinajpur':   (88.68, 25.65),
        'Faridpur':   (89.85, 23.60),
        'Feni':       (91.42, 23.03),
        'Ishurdi':    (89.05, 24.13),
        'Jessore':    (89.17, 23.18),
        'Khepupara':  (90.23, 21.98),
        'Khulna':     (89.53, 22.78),
        'Kutubdia':   (91.85, 21.82),
        'M.court':    (91.10, 22.87),
        'Madaripur':  (90.18, 23.17),
        'Mongla':     (89.60, 22.33),
        'Mymensingh': (90.43, 24.72),
        'Patuakhali': (90.33, 22.33),
        'Rajshahi':   (88.70, 24.37),
        'Rangamati':  (92.20, 22.53),
        'Rangpur':    (89.23, 25.73),
        'Sandwip':    (91.43, 22.48),
        'Satkhira':   (89.08, 22.72),
        'Sitakunda':  (91.70, 22.58),
        'Srimangal':  (91.73, 24.30),
        'Sylhet':     (91.88, 24.90),
        'Tangail':    (89.92, 24.25),
        'Teknaf':     (92.30, 20.87),
        'Chuadanga':  (88.87, 23.65),
        'Sydpur':     (88.88, 25.78),
    }


def _draw_bangladesh_basemap(ax):
    """
    Draw Natural Earth basemap on ax.
    Ocean background = light blue, neighbours = light green, Bangladesh = white.
    Adds a public-domain caption note at bottom-left.
    """
    ax.set_facecolor('#d6eaf8')          # light ocean blue

    bangladesh, neighbours = load_natural_earth_map()

    if neighbours is not None and not neighbours.empty:
        neighbours.plot(ax=ax, color='#e8f5e9', edgecolor='#4a4a4a', linewidth=1.0)
    if bangladesh is not None and not bangladesh.empty:
        bangladesh.plot(ax=ax, color='white', edgecolor='#2c2c2c', linewidth=1.4)

    # fixed view extent
    ax.set_xlim(87.8, 92.8)
    ax.set_ylim(20.5, 26.7)

    # geographical text labels
    ax.text(88.4, 23.0, 'I N D I A',
            fontsize=14, fontweight='bold', color='#1a5276', ha='center')
    ax.text(91.0, 25.5, 'I N D I A',
            fontsize=14, fontweight='bold', color='#1a5276', ha='center')
    ax.text(91.7, 23.8, 'I N D I A',
            fontsize=14, fontweight='bold', color='#1a5276', ha='center')
    ax.text(90.3, 21.0, 'B A Y  O F  B E N G A L',
            fontsize=15, fontweight='bold', color='#1a5276', ha='center')

    # public-domain caption note
    ax.text(0.01, 0.01,
            'Base map: Natural Earth (public domain, naturalearthdata.com)',
            transform=ax.transAxes, fontsize=9, color='grey',
            verticalalignment='bottom')


def create_beautiful_colormap():
    """Dark-blue -> red gradient colormap."""
    colors = [
        '#000080', '#0000FF', '#4169E1', '#87CEEB', '#E0FFFF',
        '#FFFACD', '#FFD700', '#FFA500', '#FF4500', '#FF0000',
        '#DC143C', '#8B0000',
    ]
    return LinearSegmentedColormap.from_list('beautiful_gradient', colors, N=256)


def create_spatial_trend_colormap():
    """Blue -> white -> red diverging colormap for trend maps."""
    colors_list = [
        '#000080', '#0033CC', '#0066FF',
        '#FFFFFF',
        '#FF3300', '#CC0000', '#800000',
    ]
    positions = [0.0, 0.167, 0.333, 0.5, 0.667, 0.833, 1.0]
    return LinearSegmentedColormap.from_list(
        'blue_white_red_spatial',
        list(zip(positions, colors_list)),
        N=256,
    )


# FIGURE 9a (scaled-down) - spatial MTE trend map + pie chart
def create_figure_9a(station_stats):
    """
    Figure 9 panel (a+b) - SCALED DOWN.
    Panel (a): map with blue-white-red trend colormap (Natural Earth basemap).
    Panel (b): pie chart of station trend categories.
    Saved as S10_Fig (PNG + TIFF).
    """
    station_coords = get_station_coordinates()
    trend_cmap     = create_spatial_trend_colormap()

    plot_data = []
    for stat in station_stats:
        if stat['station'] in station_coords:
            lon, lat = station_coords[stat['station']]
            plot_data.append({
                'station':              stat['station'],
                'lon':                  lon,
                'lat':                  lat,
                'mte_trend_per_decade': stat['mte_trend_per_decade'],
                'trend_significant':    stat['trend_significant'],
            })
    plot_df = pd.DataFrame(plot_data)

    # figure layout
    fig = plt.figure(figsize=(11.2, 7.1), facecolor='white', dpi=600)
    fig.patch.set_facecolor('white')

    # panel (a): spatial trend map
    ax1 = plt.subplot(1, 3, (1, 2))
    _draw_bangladesh_basemap(ax1)

    sig_data    = plot_df[plot_df['trend_significant'] == True]
    nonsig_data = plot_df[plot_df['trend_significant'] == False]

    if len(nonsig_data) > 0:
        ax1.scatter(nonsig_data['lon'], nonsig_data['lat'],
                    c=nonsig_data['mte_trend_per_decade'],
                    s=32, cmap=trend_cmap, alpha=0.7,
                    vmin=-5, vmax=5,
                    edgecolors='black', linewidth=0.5, zorder=5)

    if len(sig_data) > 0:
        ax1.scatter(sig_data['lon'], sig_data['lat'],
                    c=sig_data['mte_trend_per_decade'],
                    s=48, cmap=trend_cmap,
                    vmin=-5, vmax=5,
                    edgecolors='black', linewidth=0.6, zorder=6)

    # station labels
    texts = []
    for _, row in plot_df.iterrows():
        texts.append(ax1.text(row['lon'], row['lat'], row['station'],
                              fontsize=7, ha='center', va='center', zorder=7))
    adjust_text(texts, ax=ax1,
                arrowprops=dict(arrowstyle='->', color='black', lw=0.4,
                                connectionstyle='arc3,rad=0.3'))

    ax1.set_title('(a)', fontsize=10, pad=7)
    ax1.set_xlabel('Longitude (°E)', fontsize=10)
    ax1.set_ylabel('Latitude (°N)', fontsize=10)
    ax1.tick_params(labelsize=7)

    # colorbar - dummy scatter ensures it always renders
    dummy = ax1.scatter(plot_df['lon'], plot_df['lat'],
                        c=plot_df['mte_trend_per_decade'],
                        s=0, cmap=trend_cmap, vmin=-5, vmax=5)
    cbar = plt.colorbar(dummy, ax=ax1, shrink=0.9, aspect=30, pad=0.02)
    cbar.ax.tick_params(labelsize=7)
    cbar.set_label('Trend (%/decade)', rotation=270, labelpad=10, fontsize=10)

    # panel (b): pie chart
    ax2 = plt.subplot(1, 3, 3)
    ax2.set_facecolor('white')

    sig_increasing    = sum(1 for s in station_stats if s['trend_significant'] and s['mte_trend_per_decade'] > 0)
    sig_decreasing    = sum(1 for s in station_stats if s['trend_significant'] and s['mte_trend_per_decade'] < 0)
    nonsig_increasing = sum(1 for s in station_stats if not s['trend_significant'] and s['mte_trend_per_decade'] > 0)
    nonsig_decreasing = sum(1 for s in station_stats if not s['trend_significant'] and s['mte_trend_per_decade'] < 0)
    no_trend          = sum(1 for s in station_stats if s['mte_trend_per_decade'] == 0)

    colors_dict = {
        'Sig. Increasing': '#FF6B6B',
        'Sig. Decreasing': '#4169E1',
        'Increasing':      '#FFB3BA',
        'Decreasing':      '#87CEEB',
        'No-trend':        '#D3D3D3',
    }

    labels, sizes, colors = [], [], []
    for key, count in [
        ('Sig. Increasing', sig_increasing),
        ('Sig. Decreasing', sig_decreasing),
        ('Increasing',      nonsig_increasing),
        ('Decreasing',      nonsig_decreasing),
        ('No-trend',        no_trend),
    ]:
        if count > 0:
            labels.append(key)
            sizes.append(count)
            colors.append(colors_dict[key])

    if sizes:
        wedges, _ = ax2.pie(sizes, labels=None, colors=colors,
                            startangle=90, radius=0.9,
                            wedgeprops={'edgecolor': 'black', 'linewidth': 0.7})

        for wedge, size in zip(wedges, sizes):
            angle = (wedge.theta2 + wedge.theta1) / 2.0
            x = 0.6 * np.cos(np.radians(angle))
            y = 0.6 * np.sin(np.radians(angle))
            pct = (size / len(station_stats)) * 100
            ax2.text(x, y, f'{pct:.1f}%', ha='center', va='center',
                     fontsize=10, fontweight='bold', color='black')

        bbox_props = dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8)
        for label, count, wedge in zip(labels, sizes, wedges):
            angle  = (wedge.theta2 + wedge.theta1) / 2.0
            radius = 1.15 if label == 'Sig. Decreasing' else 1.05
            x = radius * np.cos(np.radians(angle))
            y = radius * np.sin(np.radians(angle))
            ax2.text(x, y, f'{label}\n{count} stations',
                     ha='center', va='center', fontsize=9,
                     fontweight='normal', bbox=bbox_props)

    ax2.set_title('(b)', fontsize=10, pad=7)

    plt.tight_layout(pad=1.6)

    # save - both PNG and TIFF, output folder Supplementary_10_11, filenames S10_Fig
    os.makedirs(OUT_DIR, exist_ok=True)

    out_path_png  = f'{OUT_DIR}/S10_Fig.png'
    out_path_tiff = f'{OUT_DIR}/S10_Fig.tiff'

    plt.savefig(out_path_png, dpi=600, bbox_inches='tight',
                facecolor='white', edgecolor='none', format='png')

    plt.savefig(out_path_tiff, dpi=600, bbox_inches='tight',
                facecolor='white', edgecolor='none', format='tiff',
                pil_kwargs={'compression': 'tiff_lzw'})

    plt.show()
    print(f'S10_Fig (PNG)  saved -> {out_path_png}')
    print(f'S10_Fig (TIFF) saved -> {out_path_tiff}')


# FIGURE 9b (scaled-down) - MTE proportion map + trend panels
def create_figure_9b(station_stats, all_events):
    """
    Figure 9 combined panel - SCALED DOWN.
    Panel (a): Spatial MTE proportion map (Natural Earth basemap).
    Panel (b): 5-year centred moving-window MTE proportion trend.
    Panel (c): Scatter - interval trend vs MTE trend (per station).
    Saved as S11_Fig (PNG + TIFF).
    """
    station_coords = get_station_coordinates()
    beautiful_cmap = create_beautiful_colormap()

    plot_data = []
    for stat in station_stats:
        if stat['station'] in station_coords:
            lon, lat = station_coords[stat['station']]
            plot_data.append({
                'station':              stat['station'],
                'lon':                  lon,
                'lat':                  lat,
                'mte_proportion':       stat['mte_proportion'],
                'mte_trend_per_decade': stat['mte_trend_per_decade'],
                'interval_trend':       stat['interval_trend'],
            })
    plot_df = pd.DataFrame(plot_data)

    fig = plt.figure(figsize=(13.3, 8.2), facecolor='white', dpi=600)
    fig.patch.set_facecolor('white')

    # panel (a): MTE proportion map (spans both rows, left two columns)
    ax1 = plt.subplot(2, 2, (1, 3))
    _draw_bangladesh_basemap(ax1)

    scatter1 = ax1.scatter(
        plot_df['lon'], plot_df['lat'],
        c=plot_df['mte_proportion'],
        s=55, cmap=beautiful_cmap,
        edgecolors='black', linewidth=0.75,
        vmin=0, vmax=1, zorder=5,
    )

    texts = []
    for _, row in plot_df.iterrows():
        texts.append(ax1.text(row['lon'], row['lat'], row['station'],
                              fontsize=7, ha='center', va='center', zorder=6))
    adjust_text(texts, ax=ax1,
                arrowprops=dict(arrowstyle='->', color='black', lw=0.4,
                                connectionstyle='arc3,rad=0.3',
                                shrinkA=5, shrinkB=5),
                expand_points=(1.5, 1.5),
                expand_text=(1.2, 1.2),
                force_points=(0.5, 0.5),
                force_text=(0.5, 0.5),
                lim=500)

    ax1.set_title('(a)', fontsize=11, pad=10)
    ax1.set_xlabel('Longitude (°E)', fontsize=10)
    ax1.set_ylabel('Latitude (°N)', fontsize=10)
    ax1.tick_params(labelsize=8)

    cbar1 = plt.colorbar(scatter1, ax=ax1, shrink=0.7, aspect=30, pad=0.02)
    cbar1.ax.tick_params(labelsize=8)
    cbar1.set_label('Proportion (%)', rotation=270, labelpad=12, fontsize=10)
    cbar1.set_ticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    cbar1.set_ticklabels(['0', '10', '20', '30', '40', '50', '60', '70', '80', '90', '100'])

    # panel (b): 5-year moving-window MTE proportion
    ax2 = plt.subplot(2, 2, 2)
    ax2.set_facecolor('white')

    start_year = min(e['year'] for e in all_events) if all_events else 1991
    end_year   = max(e['year'] for e in all_events) if all_events else 2024

    all_windows_data = {}
    for window_start in range(start_year, end_year - 4 + 1):
        window_end    = window_start + 4
        window_center = window_start + 2
        window_events = [e for e in all_events
                         if window_start <= e['year'] <= window_end]

        if window_events:
            mte_count   = sum(1 for e in window_events if e['event_type'] == 'MTE')
            total_count = len(window_events)
            mte_proportion = mte_count / total_count if total_count > 0 else 0
            all_windows_data[window_center] = mte_proportion

    if all_windows_data:
        window_centers     = list(all_windows_data.keys())
        window_proportions = list(all_windows_data.values())
        window_proportions_pct = [p * 100 for p in window_proportions]

        ax2.plot(window_centers, window_proportions_pct, 'o',
                 color='#1E88E5', markersize=5.5, alpha=0.9,
                 linestyle='-', label='5-year moving window', linewidth=1.4)

        if len(window_centers) > 1:
            slope, intercept, r_value, p_value, std_err = stats.linregress(
                window_centers, window_proportions_pct)
            trend_line = [slope * yr + intercept for yr in window_centers]
            ax2.plot(window_centers, trend_line, ':',
                     color='#D32F2F', linewidth=1.9, label='Increasing Trend')

            # p-value box - conditional color (matching original fig 9b logic)
            if p_value < 0.05:
                box_color = 'lightgreen'
                p_text    = 'p < 0.05' if p_value < 0.01 else f'p = {p_value:.3f}'
            else:
                box_color = 'lightcoral'
                p_text    = f'p = {p_value:.3f}'

            ax2.text(0.02, 0.98, p_text, transform=ax2.transAxes,
                     fontsize=8, fontweight='bold',
                     bbox=dict(boxstyle='round,pad=0.35', facecolor=box_color, alpha=0.85),
                     verticalalignment='top', horizontalalignment='left')

    ax2.set_xlabel('Year', fontsize=10)
    ax2.set_ylabel('MTEs Proportion (%)', fontsize=10)
    ax2.set_title('(b)', fontsize=10, pad=7)
    ax2.tick_params(labelsize=8.5)
    ax2.set_xticks(range(1991, 2025, 3))
    ax2.set_xticklabels(range(1991, 2025, 3), rotation=0)
    ax2.legend(fontsize=8.5, loc='lower right')

    # panel (c): interval trend vs MTE trend scatter
    ax3 = plt.subplot(2, 2, 4)
    ax3.set_facecolor('white')

    mte_trends      = [s['mte_trend_per_decade'] for s in station_stats]
    interval_trends = [s['interval_trend']       for s in station_stats]

    opposite_trends = []
    same_trends     = []
    for i, (mte_tr, int_tr) in enumerate(zip(mte_trends, interval_trends)):
        if (mte_tr > 0 and int_tr < 0) or (mte_tr < 0 and int_tr > 0):
            opposite_trends.append(i)
        else:
            same_trends.append(i)

    if same_trends:
        same_mte = [mte_trends[i]      for i in same_trends]
        same_int = [interval_trends[i] for i in same_trends]
        ax3.scatter(same_int, same_mte, c='#E91E63', s=38, alpha=0.85,
                    edgecolor='darkred', linewidth=1.0, label='Same direction')

    if opposite_trends:
        opp_mte = [mte_trends[i]      for i in opposite_trends]
        opp_int = [interval_trends[i] for i in opposite_trends]
        ax3.scatter(opp_int, opp_mte, c='#1976D2', s=38, alpha=0.85,
                    edgecolor='darkblue', linewidth=1.0, label='Opposite trends')

    if len(mte_trends) > 1 and len(interval_trends) > 1:
        correlation, corr_p_value = stats.pearsonr(interval_trends, mte_trends)

        # R-value box - bottom right
        ax3.text(0.98, 0.02, f'R = {correlation:.2f}',
                 transform=ax3.transAxes, fontsize=8.5, fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.35', facecolor='white', alpha=0.85),
                 ha='right', va='bottom')

        # p-value box - bottom left with conditional color
        if corr_p_value < 0.05:
            box_color = 'lightgreen'
            p_text    = 'p < 0.05' if corr_p_value < 0.01 else f'p = {corr_p_value:.3f}'
        else:
            box_color = 'lightcoral'
            p_text    = f'p = {corr_p_value:.3f}'

        ax3.text(0.02, 0.02, p_text, transform=ax3.transAxes,
                 fontsize=8, fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.35', facecolor=box_color, alpha=0.85),
                 ha='left', va='bottom')

    ax3.set_xlabel('Interval Trend (days/year)', fontsize=10)
    ax3.set_ylabel('MTEs Trend (%/decade)', fontsize=10)
    ax3.set_title('(c)', fontsize=10, pad=7)
    ax3.tick_params(labelsize=8.5)
    ax3.legend(fontsize=8.5, loc='upper left')
    ax3.axhline(y=0, color='black', linestyle='-', alpha=0.3, linewidth=0.8)
    ax3.axvline(x=0, color='black', linestyle='-', alpha=0.3, linewidth=0.8)

    plt.tight_layout(pad=1.6)

    # save - both PNG and TIFF, output folder Supplementary_10_11, filenames S11_Fig
    os.makedirs(OUT_DIR, exist_ok=True)

    out_path_png  = f'{OUT_DIR}/S11_Fig.png'
    out_path_tiff = f'{OUT_DIR}/S11_Fig.tiff'

    plt.savefig(out_path_png, dpi=600, bbox_inches='tight',
                facecolor='white', edgecolor='none', format='png')

    plt.savefig(out_path_tiff, dpi=600, bbox_inches='tight',
                facecolor='white', edgecolor='none', format='tiff',
                pil_kwargs={'compression': 'tiff_lzw'})

    plt.show()
    print(f'S11_Fig (PNG)  saved -> {out_path_png}')
    print(f'S11_Fig (TIFF) saved -> {out_path_tiff}')


# main
def main():
    print("=" * 60)
    print("FIGURE 9: MTE Analysis")
    print("=" * 60)

    print("\nLoading data...")
    df = load_data()

    print(f"\nUsing fixed thresholds: Tmax >= {TEMP_THRESHOLD} C, "
          f"Rainfall >= {RAIN_THRESHOLD} mm")

    print("\nAnalysing MTE statistics with 5-year CENTRED moving windows...")
    station_stats, all_events = calculate_station_mte_statistics(df)

    print(f"\nFound {len(all_events)} classified events across {len(station_stats)} stations")

    total_stes = sum(1 for e in all_events if e['event_type'] == 'STE')
    total_mtes = sum(1 for e in all_events if e['event_type'] == 'MTE')
    total_ltes = sum(1 for e in all_events if e['event_type'] == 'LTE')

    print(f"\nEvent Distribution:")
    print(f"  STEs: {total_stes} ({total_stes / len(all_events) * 100:.1f}%)")
    print(f"  MTEs: {total_mtes} ({total_mtes / len(all_events) * 100:.1f}%)")
    print(f"  LTEs: {total_ltes} ({total_ltes / len(all_events) * 100:.1f}%)")

    high_mte_stations = sum(1 for s in station_stats if s['mte_proportion'] > 0.5)
    print(f"\n  Stations with MTEs > 50%: {high_mte_stations}/{len(station_stats)} "
          f"({high_mte_stations / len(station_stats) * 100:.1f}%)")

    sig_increasing = sum(1 for s in station_stats
                         if s['trend_significant'] and s['mte_trend_per_decade'] > 0)
    sig_decreasing = sum(1 for s in station_stats
                         if s['trend_significant'] and s['mte_trend_per_decade'] < 0)
    print(f"\nTrend Analysis:")
    print(f"  Significant increasing: {sig_increasing} stations")
    print(f"  Significant decreasing: {sig_decreasing} stations")

    # national 5-year window trend + debug print
    print("\n" + "=" * 60)
    print("MOVING WINDOW EXPLANATION:")
    print("=" * 60)
    print("5-year CENTRED moving window (climatology standard)")
    print("  e.g. 1991-1995 data -> plotted at centre year 1993")
    print("=" * 60)

    if all_events:
        start_year = min(e['year'] for e in all_events)
        end_year   = max(e['year'] for e in all_events)
        window_data = []
        for ws in range(start_year, end_year - 4 + 1):
            we = ws + 4
            wc = ws + 2
            we_events = [e for e in all_events if ws <= e['year'] <= we]
            if we_events:
                mte_prop = sum(1 for e in we_events if e['event_type'] == 'MTE') / len(we_events)
                window_data.append((wc, mte_prop))
                if ws <= 1993:
                    print(f"Window {ws}-{we} -> centered at {wc}: {mte_prop:.3f}")

        if len(window_data) > 1:
            wy, wp = zip(*window_data)
            slope, _, _, p_value, _ = stats.linregress(wy, wp)
            national_trend = slope * 10
            print(f"\nNational MTEs trend: {national_trend:.2f}% per decade")
            print(f"Significance: p = {p_value:.4f} "
                  f"{'(significant)' if p_value < 0.05 else '(not significant)'}")

    print("\nCreating Figure S10 (spatial trend + pie chart)...")
    create_figure_9a(station_stats)

    print("\nCreating Figure S11 (proportion map + trend panels)...")
    create_figure_9b(station_stats, all_events)

    # save CSVs
    print("\nSaving CSVs...")
    os.makedirs(OUT_DIR, exist_ok=True)

    station_df = pd.DataFrame([{
        'Station':              s['station'],
        'STE_Proportion':       s['ste_proportion'],
        'MTE_Proportion':       s['mte_proportion'],
        'LTE_Proportion':       s['lte_proportion'],
        'Total_Events':         s['total_events'],
        'MTE_Trend_per_decade': s['mte_trend_per_decade'],
        'Trend_P_value':        s['trend_p_value'],
        'Trend_Significant':    s['trend_significant'],
        'Avg_Interval':         s['avg_interval'],
        'Interval_Trend':       s['interval_trend'],
    } for s in station_stats])
    station_df.to_csv(f'{OUT_DIR}/station_mte_statistics.csv', index=False)

    events_df = pd.DataFrame(all_events)
    events_df.to_csv(f'{OUT_DIR}/classified_events.csv', index=False)

    print("\n" + "=" * 60)
    print("COMPLETED!")
    print("=" * 60)
    print(f"S10_Fig (PNG/TIFF) -> {OUT_DIR}/S10_Fig.png , {OUT_DIR}/S10_Fig.tiff")
    print(f"S11_Fig (PNG/TIFF) -> {OUT_DIR}/S11_Fig.png , {OUT_DIR}/S11_Fig.tiff")
    print(f"CSV files saved    -> {OUT_DIR}/")
    print(f"Heatwave threshold : Tmax >= {TEMP_THRESHOLD} C for >= 3 consecutive days")
    print(f"Heavy rain threshold: Rainfall >= {RAIN_THRESHOLD} mm")
    print("Missing values (***/**/* / NA / blank) cleaned -> NaN")
    print("Base map: Natural Earth SHP (CC0, public domain)")
    print("Output folder: Supplementary_10_11")
    print("=" * 60)


if __name__ == '__main__':
    main()