
# LTE Analysis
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

# PATHS
DATA_CSV = r'/content/drive/MyDrive/Paper_Revision_Percentile/Data/Merged_Weather_1991_2024_Mar_Apr_May.csv'
NE_SHP   = r'/content/drive/MyDrive/Paper_Revision_Percentile/Data/ne_10m_admin_0_countries_bdg.shp'

# output folder + filenames (per journal requirement)
OUT_DIR       = r'/content/drive/MyDrive/Journal_Requirments/Figure_7'
OUT_PNG_NAME  = 'Fig_7.png'
OUT_TIFF_NAME = 'Fig_7.tiff'

# missing-value placeholders
MISSING_PLACEHOLDERS = ["***", "**", "*", "", " ", "NA", "N/A", "na", "n/a"]

# fixed thresholds
TEMP_THRESHOLD = 36   # degC (Tmax >= 36 for >= 3 consecutive days -> heatwave)
RAIN_THRESHOLD = 44   # mm (rainfall >= 44 mm -> heavy rain)


# DATA LOADING

def load_data():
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

    for col in ['max_temp', 'min_temp', 'rainfall', 'humidity']:
        if col in df.columns:
            df[col] = df[col].replace(MISSING_PLACEHOLDERS, np.nan)
            df[col] = pd.to_numeric(df[col], errors='coerce')

    return df


# HEATWAVE IDENTIFICATION

def identify_heatwaves(df, station, temp_threshold=TEMP_THRESHOLD, min_duration=3):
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


# HEAVY RAIN IDENTIFICATION

def identify_heavy_rain(station_data, rain_threshold=RAIN_THRESHOLD):
    return station_data[station_data['rainfall'] >= rain_threshold].copy()


# CONSECUTIVE HW -> HR EVENTS

def find_consecutive_hw_hr_events(df, station, max_interval=7):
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


# EVENT CLASSIFICATION (STE / MTE / LTE)

def classify_events_by_interval(events):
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


# 5-YEAR CENTRED MOVING WINDOWS

def calculate_5year_windows(classified_events, start_year=1991, end_year=2024):
    # 5-year centred moving window
    # window 1991-1995 -> plotted at centre year 1993
    # window 2020-2024 -> plotted at centre year 2022 (last possible point)
    windows = []

    for window_start in range(start_year, end_year - 4 + 1):
        window_end    = window_start + 4
        window_center = window_start + 2          # centred year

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


# STATION-LEVEL LTE STATISTICS

def calculate_station_lte_statistics(df):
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
                lte_proportions = [w['lte_proportion'] for w in windows]
                avg_intervals   = [w['avg_interval']   for w in windows]

                slope, intercept, r_value, p_value, std_err = stats.linregress(
                    window_years, lte_proportions)
                lte_trend_per_decade = slope * 10
                trend_significant    = p_value < 0.05

                interval_slope, _, _, _, _ = stats.linregress(window_years, avg_intervals)
                interval_trend = interval_slope

                avg_interval = np.mean([e['time_interval'] for e in classified_events])
            else:
                lte_trend_per_decade = 0
                trend_significant    = False
                p_value              = 1.0
                interval_trend       = 0
                avg_interval         = (np.mean([e['time_interval'] for e in classified_events])
                                        if classified_events else 0)

            station_stats.append({
                'station':              station,
                'ste_proportion':       ste_proportion,
                'mte_proportion':       mte_proportion,
                'lte_proportion':       lte_proportion,
                'total_events':         total_count,
                'lte_trend_per_decade': lte_trend_per_decade,
                'trend_p_value':        p_value,
                'trend_significant':    trend_significant,
                'avg_interval':         avg_interval,
                'interval_trend':       interval_trend,
            })

    return station_stats, all_events


# MAP HELPERS

def load_natural_earth_map():
    try:
        world      = gpd.read_file(NE_SHP)
        bangladesh = world[world['ADMIN'] == 'Bangladesh']
        neighbours = world[world['ADMIN'].isin(['India', 'Myanmar'])]
        return bangladesh, neighbours
    except Exception as e:
        print(f"  Could not load Natural Earth shapefile: {e}")
        return None, None


def get_station_coordinates():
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
        'Kutubdia':   (91.85, 21.81),
        'Teknaf':     (92.30, 20.86),
    }


def _draw_bangladesh_basemap(ax):
    ax.set_facecolor('#d6eaf8')

    bangladesh, neighbours = load_natural_earth_map()

    if neighbours is not None and not neighbours.empty:
        neighbours.plot(ax=ax, color='#e8f5e9', edgecolor='#4a4a4a', linewidth=0.6)
    if bangladesh is not None and not bangladesh.empty:
        bangladesh.plot(ax=ax, color='white', edgecolor='#2c2c2c', linewidth=0.85)

    ax.set_xlim(87.8, 92.8)
    ax.set_ylim(20.5, 26.7)

    ax.text(88.4, 23.0, 'I N D I A',
            fontsize=8.5, fontweight='bold', color='#1a5276', ha='center')
    ax.text(91.0, 25.5, 'I N D I A',
            fontsize=8.5, fontweight='bold', color='#1a5276', ha='center')
    ax.text(91.7, 23.8, 'I N D I A',
            fontsize=8.5, fontweight='bold', color='#1a5276', ha='center')
    ax.text(90.3, 21.0, 'B A Y  O F  B E N G A L',
            fontsize=9, fontweight='bold', color='#1a5276', ha='center')

    ax.text(0.01, 0.01,
            'Base map: Natural Earth (public domain, naturalearthdata.com)',
            transform=ax.transAxes, fontsize=5.5, color='grey',
            verticalalignment='bottom')


def create_beautiful_colormap():
    colors = [
        '#000080', '#0000FF', '#4169E1', '#87CEEB', '#E0FFFF',
        '#FFFACD', '#FFD700', '#FFA500', '#FF4500', '#FF0000',
        '#DC143C', '#8B0000',
    ]
    return LinearSegmentedColormap.from_list('beautiful_gradient', colors, N=256)


def create_spatial_trend_colormap():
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


# COMBINED FIGURE (5 panels in one figure) -> saved as Fig_7.png and Fig_7.tiff

def create_combined_figure(station_stats, all_events):
    # combined figure (scaled-down, proportions preserved): 5 panels
    station_coords = get_station_coordinates()
    beautiful_cmap = create_beautiful_colormap()
    trend_cmap     = create_spatial_trend_colormap()

    plot_data = []
    for stat in station_stats:
        if stat['station'] in station_coords:
            lon, lat = station_coords[stat['station']]
            plot_data.append({
                'station':              stat['station'],
                'lon':                  lon,
                'lat':                  lat,
                'lte_proportion':       stat['lte_proportion'],
                'lte_trend_per_decade': stat['lte_trend_per_decade'],
                'trend_significant':    stat['trend_significant'],
                'interval_trend':       stat['interval_trend'],
            })
    plot_df = pd.DataFrame(plot_data)

    fig = plt.figure(figsize=(17.2, 16.15), facecolor='white', dpi=600)
    fig.patch.set_facecolor('white')

    gs = fig.add_gridspec(
        6, 2,
        width_ratios=[1.1, 1.0],
        height_ratios=[1, 1, 1, 1, 1, 1],
        hspace=0.42,
        wspace=0.10,
    )

    # Panel (a): LTE Proportion Map
    ax_a = fig.add_subplot(gs[0:3, 0])
    _draw_bangladesh_basemap(ax_a)

    scatter_a = ax_a.scatter(
        plot_df['lon'], plot_df['lat'],
        c=plot_df['lte_proportion'],
        s=75, cmap=beautiful_cmap,
        edgecolors='black', linewidth=0.9,
        vmin=0, vmax=1, zorder=5,
    )

    texts_a = []
    for _, row in plot_df.iterrows():
        texts_a.append(ax_a.text(row['lon'], row['lat'], row['station'],
                                 fontsize=8, ha='center', va='center', zorder=6))
    adjust_text(texts_a, ax=ax_a,
                arrowprops=dict(arrowstyle='->', color='black', lw=0.5,
                                connectionstyle='arc3,rad=0.3',
                                shrinkA=5, shrinkB=5),
                expand_points=(1.5, 1.5), expand_text=(1.2, 1.2),
                force_points=(0.5, 0.5), force_text=(0.5, 0.5),
                lim=500)

    ax_a.set_title('(a)', fontsize=14.5, pad=12, loc='left', fontweight='bold')
    ax_a.set_xlabel('Longitude (°E)', fontsize=13)
    ax_a.set_ylabel('Latitude (°N)', fontsize=13)
    ax_a.tick_params(labelsize=11)

    cbar_a = plt.colorbar(scatter_a, ax=ax_a, shrink=0.65, aspect=30, pad=0.02)
    cbar_a.ax.tick_params(labelsize=10)
    cbar_a.set_label('LTE Proportion (%)', rotation=270, labelpad=15, fontsize=13)
    cbar_a.set_ticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    cbar_a.set_ticklabels(['0', '20', '40', '60', '80', '100'])

    # Panel (c): LTE Trend Map
    ax_c = fig.add_subplot(gs[3:6, 0])
    _draw_bangladesh_basemap(ax_c)

    sig_data    = plot_df[plot_df['trend_significant'] == True]
    nonsig_data = plot_df[plot_df['trend_significant'] == False]

    if len(nonsig_data) > 0:
        ax_c.scatter(nonsig_data['lon'], nonsig_data['lat'],
                     c=nonsig_data['lte_trend_per_decade'],
                     s=45, cmap=trend_cmap, alpha=0.7,
                     vmin=-5, vmax=5,
                     edgecolors='black', linewidth=0.6, zorder=5)

    if len(sig_data) > 0:
        ax_c.scatter(sig_data['lon'], sig_data['lat'],
                     c=sig_data['lte_trend_per_decade'],
                     s=70, cmap=trend_cmap,
                     vmin=-5, vmax=5,
                     edgecolors='black', linewidth=0.7, zorder=6)

    texts_c = []
    for _, row in plot_df.iterrows():
        texts_c.append(ax_c.text(row['lon'], row['lat'], row['station'],
                                 fontsize=8, ha='center', va='center', zorder=7))
    adjust_text(texts_c, ax=ax_c,
                arrowprops=dict(arrowstyle='->', color='black', lw=0.5,
                                connectionstyle='arc3,rad=0.3'))

    ax_c.set_title('(c)', fontsize=14.5, pad=12, loc='left', fontweight='bold')
    ax_c.set_xlabel('Longitude (°E)', fontsize=13)
    ax_c.set_ylabel('Latitude (°N)', fontsize=13)
    ax_c.tick_params(labelsize=11)

    dummy_c = ax_c.scatter(plot_df['lon'], plot_df['lat'],
                           c=plot_df['lte_trend_per_decade'],
                           s=0, cmap=trend_cmap, vmin=-5, vmax=5)
    cbar_c = plt.colorbar(dummy_c, ax=ax_c, shrink=0.65, aspect=30, pad=0.02)
    cbar_c.ax.tick_params(labelsize=10)
    cbar_c.set_label('Trend (%/decade)', rotation=270, labelpad=12, fontsize=13)

    # Panel (b): Pie chart
    ax_b = fig.add_subplot(gs[0:2, 1])
    ax_b.set_facecolor('white')

    sig_increasing    = sum(1 for s in station_stats if s['trend_significant'] and s['lte_trend_per_decade'] > 0)
    sig_decreasing    = sum(1 for s in station_stats if s['trend_significant'] and s['lte_trend_per_decade'] < 0)
    nonsig_increasing = sum(1 for s in station_stats if not s['trend_significant'] and s['lte_trend_per_decade'] > 0)
    nonsig_decreasing = sum(1 for s in station_stats if not s['trend_significant'] and s['lte_trend_per_decade'] < 0)
    no_trend          = sum(1 for s in station_stats if s['lte_trend_per_decade'] == 0)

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
        wedges, _ = ax_b.pie(sizes, labels=None, colors=colors,
                             startangle=90, radius=0.9,
                             wedgeprops={'edgecolor': 'black', 'linewidth': 0.9})

        for wedge, size in zip(wedges, sizes):
            angle = (wedge.theta2 + wedge.theta1) / 2.0
            x = 0.6 * np.cos(np.radians(angle))
            y = 0.6 * np.sin(np.radians(angle))
            pct = (size / len(station_stats)) * 100
            ax_b.text(x, y, f'{pct:.1f}%', ha='center', va='center',
                      fontsize=13, fontweight='bold', color='black')

        bbox_props = dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8)
        for label, count, wedge in zip(labels, sizes, wedges):
            angle  = (wedge.theta2 + wedge.theta1) / 2.0
            radius = 1.18 if label == 'Sig. Decreasing' else 1.07
            x = radius * np.cos(np.radians(angle))
            y = radius * np.sin(np.radians(angle))
            ax_b.text(x, y, f'{label}\n{count} stations',
                      ha='center', va='center', fontsize=12,
                      fontweight='normal', bbox=bbox_props)

    ax_b.set_title('(b)', fontsize=14.5, pad=9, loc='left', fontweight='bold')

    # Panel (d): 5-year centred moving-window
    ax_d = fig.add_subplot(gs[2:4, 1])
    ax_d.set_facecolor('white')

    start_year = min(e['year'] for e in all_events) if all_events else 1991
    end_year   = max(e['year'] for e in all_events) if all_events else 2024

    all_windows_data = {}
    for window_start in range(start_year, end_year - 4 + 1):
        window_end    = window_start + 4
        window_center = window_start + 2
        window_events = [e for e in all_events
                         if window_start <= e['year'] <= window_end]

        if window_events:
            lte_count      = sum(1 for e in window_events if e['event_type'] == 'LTE')
            total_count    = len(window_events)
            lte_proportion = lte_count / total_count if total_count > 0 else 0
            all_windows_data[window_center] = lte_proportion

    if all_windows_data:
        window_centers         = list(all_windows_data.keys())
        window_proportions     = list(all_windows_data.values())
        window_proportions_pct = [p * 100 for p in window_proportions]

        ax_d.plot(window_centers, window_proportions_pct, 'o',
                  color='#1E88E5', markersize=7, alpha=0.9,
                  linestyle='-', label='5-year centred moving window', linewidth=1.8)

        if len(window_centers) > 1:
            slope, intercept, r_value, p_value, std_err = stats.linregress(
                window_centers, window_proportions_pct)
            trend_line = [slope * yr + intercept for yr in window_centers]
            ax_d.plot(window_centers, trend_line, ':',
                      color='#D32F2F', linewidth=2.4, label='Trend (linear fit)')

            if p_value < 0.05:
                ax_d.text(0.02, 0.95, 'p < 0.05', transform=ax_d.transAxes,
                          fontsize=9.5, fontweight='bold',
                          bbox=dict(boxstyle='round,pad=0.4',
                                    facecolor='lightgreen', alpha=0.85),
                          verticalalignment='top')

    ax_d.set_xlabel('Year', fontsize=13)
    ax_d.set_ylabel('LTEs Proportion (%)', fontsize=13)
    ax_d.set_title('(d)', fontsize=14.5, pad=9, loc='left', fontweight='bold')
    ax_d.tick_params(labelsize=11)

    ax_d.set_xlim(1992, 2023)
    ax_d.set_xticks(range(1993, 2023, 3))
    ax_d.set_xticklabels(range(1993, 2023, 3), rotation=0)

    ax_d.annotate(
        '(5-year centered moving window; each point represents a 5-year period)',
        xy=(0.99, 0.03), xycoords='axes fraction',
        fontsize=6.5, color='dimgray', ha='right', va='bottom',
        style='italic',
    )

    ax_d.legend(fontsize=11, loc='upper right')

    # Panel (e): Interval trend vs LTE trend
    ax_e = fig.add_subplot(gs[4:6, 1])
    ax_e.set_facecolor('white')

    lte_trends      = [s['lte_trend_per_decade'] for s in station_stats]
    interval_trends = [s['interval_trend']       for s in station_stats]

    opposite_trends = []
    same_trends     = []
    for i, (lte_tr, int_tr) in enumerate(zip(lte_trends, interval_trends)):
        if (lte_tr > 0 and int_tr < 0) or (lte_tr < 0 and int_tr > 0):
            opposite_trends.append(i)
        else:
            same_trends.append(i)

    if same_trends:
        ax_e.scatter(
            [interval_trends[i] for i in same_trends],
            [lte_trends[i]      for i in same_trends],
            c='#E91E63', s=48, alpha=0.85,
            edgecolor='darkred', linewidth=1.2, label='Same direction',
        )

    if opposite_trends:
        ax_e.scatter(
            [interval_trends[i] for i in opposite_trends],
            [lte_trends[i]      for i in opposite_trends],
            c='#1976D2', s=48, alpha=0.85,
            edgecolor='darkblue', linewidth=1.2, label='Opposite trends',
        )

    if len(lte_trends) > 1 and len(interval_trends) > 1:
        correlation, corr_p_value = stats.pearsonr(interval_trends, lte_trends)
        ax_e.text(0.98, 0.04, f'R = {correlation:.2f}',
                  transform=ax_e.transAxes, fontsize=9.5, fontweight='bold',
                  bbox=dict(boxstyle='round,pad=0.4', facecolor='white', alpha=0.85),
                  ha='right', va='bottom')
        if corr_p_value < 0.01:
            ax_e.text(0.98, 0.16, 'p < 0.01',
                      transform=ax_e.transAxes, fontsize=11, fontweight='bold',
                      bbox=dict(boxstyle='round,pad=0.4',
                                facecolor='lightgreen', alpha=0.85),
                      ha='right', va='bottom')

    ax_e.set_xlabel('Interval Trend (days/year)', fontsize=13)
    ax_e.set_ylabel('LTEs Trend (%/decade)', fontsize=13)
    ax_e.set_title('(e)', fontsize=14.5, pad=9, loc='left', fontweight='bold')
    ax_e.tick_params(labelsize=11)
    ax_e.legend(fontsize=11, loc='upper left')
    ax_e.axhline(y=0, color='black', linestyle='-', alpha=0.3, linewidth=0.9)
    ax_e.axvline(x=0, color='black', linestyle='-', alpha=0.3, linewidth=0.9)

    # Save (create output folder, then save PNG and TIFF versions)
    os.makedirs(OUT_DIR, exist_ok=True)

    out_path_png  = os.path.join(OUT_DIR, OUT_PNG_NAME)
    out_path_tiff = os.path.join(OUT_DIR, OUT_TIFF_NAME)

    # PNG output
    plt.savefig(out_path_png, dpi=600, bbox_inches='tight',
                facecolor='white', edgecolor='none', format='png')

    # TIFF output (journal-required format, same figure, LZW compression to keep file size reasonable)
    plt.savefig(out_path_tiff, dpi=600, bbox_inches='tight',
                facecolor='white', edgecolor='none', format='tiff',
                pil_kwargs={'compression': 'tiff_lzw'})

    plt.show()
    print(f'Combined figure saved (PNG)  -> {out_path_png}')
    print(f'Combined figure saved (TIFF) -> {out_path_tiff}')


# MAIN

def main():
    print("=" * 60)
    print("COMBINED FIGURE: LTE Analysis (5 panels) -> Figure_7")
    print("=" * 60)

    print("\nLoading data...")
    df = load_data()

    print(f"\nUsing fixed thresholds: Tmax >= {TEMP_THRESHOLD} degC, "
          f"Rainfall >= {RAIN_THRESHOLD} mm")

    print("\nAnalysing LTE statistics with 5-year CENTRED moving windows...")
    station_stats, all_events = calculate_station_lte_statistics(df)

    print(f"\nFound {len(all_events)} classified events across "
          f"{len(station_stats)} stations")

    total_stes = sum(1 for e in all_events if e['event_type'] == 'STE')
    total_mtes = sum(1 for e in all_events if e['event_type'] == 'MTE')
    total_ltes = sum(1 for e in all_events if e['event_type'] == 'LTE')
    total_all  = len(all_events)

    print(f"\nEvent Distribution:")
    print(f"  STEs: {total_stes} ({total_stes / total_all * 100:.1f}%)")
    print(f"  MTEs: {total_mtes} ({total_mtes / total_all * 100:.1f}%)")
    print(f"  LTEs: {total_ltes} ({total_ltes / total_all * 100:.1f}%)")

    high_lte = sum(1 for s in station_stats if s['lte_proportion'] > 0.5)
    print(f"\n  Stations with LTEs > 50%: {high_lte}/{len(station_stats)} "
          f"({high_lte / len(station_stats) * 100:.1f}%)")

    sig_inc = sum(1 for s in station_stats
                  if s['trend_significant'] and s['lte_trend_per_decade'] > 0)
    sig_dec = sum(1 for s in station_stats
                  if s['trend_significant'] and s['lte_trend_per_decade'] < 0)
    print(f"\nTrend Analysis:")
    print(f"  Significant increasing: {sig_inc} stations")
    print(f"  Significant decreasing: {sig_dec} stations")

    # moving-window debug
    print("\n" + "=" * 60)
    print("MOVING WINDOW (centred) - first few windows:")
    print("  e.g. 1991-1995 data -> plotted at centre year 1993")
    print("       2020-2024 data -> plotted at centre year 2022  (last point)")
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
                lte_prop = (sum(1 for e in we_events if e['event_type'] == 'LTE')
                            / len(we_events))
                window_data.append((wc, lte_prop))
                if ws <= 1993:
                    print(f"  Window {ws}-{we} -> centred at {wc}: "
                          f"LTE proportion = {lte_prop:.3f}")

        if len(window_data) > 1:
            wy, wp = zip(*window_data)
            slope, _, _, p_value, _ = stats.linregress(wy, wp)
            national_trend = slope * 10
            print(f"\n  National LTEs trend: {national_trend:.2f}% per decade")
            print(f"  Significance: p = {p_value:.4f} "
                  f"({'significant' if p_value < 0.05 else 'not significant'})")
            print(f"\n  Last centred window: {end_year - 4}-{end_year} "
                  f"-> centre year {end_year - 2}  (x-axis capped at 2023)")

    print("\nCreating combined figure (5 panels)...")
    create_combined_figure(station_stats, all_events)

    # save CSVs (kept in same Figure_7 output folder)
    print("\nSaving CSVs...")
    os.makedirs(OUT_DIR, exist_ok=True)

    station_df = pd.DataFrame([{
        'Station':              s['station'],
        'STE_Proportion':       s['ste_proportion'],
        'MTE_Proportion':       s['mte_proportion'],
        'LTE_Proportion':       s['lte_proportion'],
        'Total_Events':         s['total_events'],
        'LTE_Trend_per_decade': s['lte_trend_per_decade'],
        'Trend_P_value':        s['trend_p_value'],
        'Trend_Significant':    s['trend_significant'],
        'Avg_Interval':         s['avg_interval'],
        'Interval_Trend':       s['interval_trend'],
    } for s in station_stats])
    station_df.to_csv(f'{OUT_DIR}/station_lte_statistics.csv', index=False)

    events_df = pd.DataFrame(all_events)
    events_df.to_csv(f'{OUT_DIR}/classified_events.csv', index=False)

    print("\n" + "=" * 60)
    print("COMPLETED!")
    print("=" * 60)
    print(f"Combined figure (PNG)  -> {OUT_DIR}/{OUT_PNG_NAME}")
    print(f"Combined figure (TIFF) -> {OUT_DIR}/{OUT_TIFF_NAME}")
    print(f"CSV files saved        -> {OUT_DIR}/")
    print(f"Heatwave threshold     : Tmax >= {TEMP_THRESHOLD} degC for >= 3 days")
    print(f"Heavy rain threshold   : Rainfall >= {RAIN_THRESHOLD} mm")
    print("Missing values cleaned  -> NaN")
    print("Base map: Natural Earth (CC0, public domain)")
    print("Reviewer fix: x-axis on panel (d) capped at 2023")
    print("Last centred window = 2020-2024 -> centre year 2022")
    print("=" * 60)


if __name__ == '__main__':
    main()