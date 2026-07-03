
# Map style: Natural Earth (public domain, https://www.naturalearthdata.com)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import geopandas as gpd
from datetime import datetime, timedelta
import seaborn as sns
from scipy import stats, interpolate
import warnings
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.patches as patches
from matplotlib.lines import Line2D
from adjustText import adjust_text
from collections import Counter
from PIL import Image
import os

Image.MAX_IMAGE_PIXELS = None  # decompression bomb fix for large 600 DPI figures

warnings.filterwarnings('ignore')
plt.style.use('default')

# PATHS
DATA_CSV = r'/content/drive/MyDrive/Paper_Revision_Percentile/Data/Merged_Weather_1991_2024_Mar_Apr_May.csv'
NE_SHP   = r'/content/drive/MyDrive/Paper_Revision_Percentile/Data/ne_10m_admin_0_countries_bdg.shp'
OUT_DIR  = r'/content/drive/MyDrive/Journal_Requirments/Figure_3'

# MISSING-VALUE PLACEHOLDERS
MISSING_PLACEHOLDERS = ["***", "**", "*", "", " ", "NA", "N/A", "na", "n/a"]

# FIXED THRESHOLDS
TEMP_THRESHOLD = 36
RAIN_THRESHOLD = 44


# TIFF HELPER
def save_as_tiff(png_path, dpi=600):
    """Create a lossless LZW-compressed TIFF from an already-saved PNG,
    preserving DPI metadata."""
    tiff_path = png_path.rsplit('.png', 1)[0] + '.tiff'
    img = Image.open(png_path)
    if img.mode != 'RGB':
        img = img.convert('RGB')
    img.save(tiff_path, format='TIFF', compression='tiff_lzw', dpi=(dpi, dpi))
    print(f'✓ TIFF saved → {tiff_path}')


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


# HEATWAVE & HEAVY-RAIN IDENTIFICATION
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


def identify_heavy_rain(station_data, rain_threshold=RAIN_THRESHOLD):
    return station_data[station_data['rainfall'] >= rain_threshold].copy()


# CHW-HR EVENT DETECTION
def find_consecutive_hw_hr_events(df, station, max_interval=7):
    heatwaves, station_data = identify_heatwaves(df, station)
    heavy_rain_days         = identify_heavy_rain(station_data)
    consecutive_events      = []

    for hw in heatwaves:
        hw_end_date    = hw['end_date']
        potential_rain = heavy_rain_days[
            (heavy_rain_days['Date'] > hw_end_date) &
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


# STATION STATISTICS
def calculate_station_statistics(df):
    stations      = df['Station'].unique()
    station_stats = []
    all_events    = []

    for station in stations:
        events = find_consecutive_hw_hr_events(df, station)
        all_events.extend(events)

        if events:
            intervals = [e['time_interval'] for e in events]
            years     = [e['year']          for e in events]

            if len(set(years)) > 1:
                slope, intercept, r_value, p_value, std_err = stats.linregress(
                    years, intervals)
                trend_per_year    = slope
                trend_significant = p_value < 0.05
            else:
                trend_per_year    = 0
                trend_significant = False
                p_value           = 1.0

            station_stats.append({
                'station':           station,
                'avg_interval':      np.mean(intervals),
                'total_events':      len(events),
                'trend_per_year':    trend_per_year,
                'trend_p_value':     p_value,
                'trend_significant': trend_significant,
                'intervals':         intervals,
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
        print(f"  ⚠  Could not load Natural Earth shapefile: {e}")
        return None, None


def get_station_coordinates():
    return {
        'Barisal':    (90.33, 22.75), 'Bhola':      (90.65, 22.68),
        'Bogra':      (89.37, 24.85), 'Chandpur':   (90.70, 23.27),
        'Comilla':    (91.18, 23.43), 'Cox_Bazar':  (91.93, 21.43),
        'Dhaka':      (90.38, 23.77), 'Dinajpur':   (88.68, 25.65),
        'Faridpur':   (89.85, 23.60), 'Feni':       (91.42, 23.03),
        'Ishurdi':    (89.05, 24.13), 'Jessore':    (89.17, 23.18),
        'Khepupara':  (90.23, 21.98), 'Khulna':     (89.53, 22.78),
        'Kutubdia':   (91.85, 21.82), 'M.court':    (91.10, 22.87),
        'Madaripur':  (90.18, 23.17), 'Mongla':     (89.60, 22.33),
        'Mymensingh': (90.43, 24.72), 'Patuakhali': (90.33, 22.33),
        'Rajshahi':   (88.70, 24.37), 'Rangamati':  (92.20, 22.53),
        'Rangpur':    (89.23, 25.73), 'Sandwip':    (91.43, 22.48),
        'Satkhira':   (89.08, 22.72), 'Sitakunda':  (91.70, 22.58),
        'Srimangal':  (91.73, 24.30), 'Sylhet':     (91.88, 24.90),
        'Tangail':    (89.92, 24.25), 'Teknaf':     (92.30, 20.87),
        'Chuadanga':  (88.87, 23.65), 'Sydpur':     (88.88, 25.78),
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
        '#000080', '#0033CC', '#0066FF', '#FFFFFF',
        '#FF3300', '#CC0000', '#800000',
    ]
    positions = [0.0, 0.167, 0.333, 0.5, 0.667, 0.833, 1.0]
    return LinearSegmentedColormap.from_list(
        'blue_white_red_extended',
        list(zip(positions, colors_list)), N=256,
    )


# COMBINED FIGURE (4 panels)
def create_combined_figure(station_stats, all_events):
    """
    Single combined figure with 4 panels (scaled-down version, proportions preserved):
      (a) Spatial average time-interval map   [top-left]
      (b) Histogram of station avg intervals  [bottom-left]
      (c) Spatial trend map                   [top-right]
      (d) Pie chart of trend categories       [bottom-right]
    """
    station_coords = get_station_coordinates()
    beautiful_cmap = create_beautiful_colormap()
    trend_cmap     = create_spatial_trend_colormap()

    # Build plot DataFrame
    plot_data = []
    for stat in station_stats:
        if stat['station'] in station_coords:
            lon, lat = station_coords[stat['station']]
            plot_data.append({
                'station':           stat['station'],
                'lon':               lon,
                'lat':               lat,
                'avg_interval':      stat['avg_interval'],
                'trend_per_year':    stat['trend_per_year'],
                'trend_significant': stat['trend_significant'],
                'total_events':      stat['total_events'],
            })
    plot_df = pd.DataFrame(plot_data)

    sig_df    = plot_df[plot_df['trend_significant'] == True]
    nonsig_df = plot_df[plot_df['trend_significant'] == False]

    # Figure + GridSpec
    fig = plt.figure(figsize=(16, 13.9), facecolor='white', dpi=600)
    fig.patch.set_facecolor('white')

    gs = fig.add_gridspec(
        2, 2,
        width_ratios=[1, 1],
        height_ratios=[1.6, 1.0],
        hspace=0.12,
        wspace=0.08,
    )

    # Panel (a): Average Interval Map [top-left]
    ax_a = fig.add_subplot(gs[0, 0])
    _draw_bangladesh_basemap(ax_a)

    scatter_a = ax_a.scatter(
        plot_df['lon'], plot_df['lat'],
        c=plot_df['avg_interval'],
        s=60, cmap=beautiful_cmap,
        edgecolors='black', linewidth=0.7,
        vmin=0, vmax=6, zorder=5,
    )

    texts_a = []
    for _, row in plot_df.iterrows():
        texts_a.append(ax_a.text(row['lon'], row['lat'], row['station'],
                                 fontsize=8, ha='center', va='center', zorder=6))
    adjust_text(texts_a, ax=ax_a,
                arrowprops=dict(arrowstyle='->', color='black', lw=0.5,
                                connectionstyle='arc3,rad=0.3'))

    ax_a.set_title('(a)', fontsize=14.5, pad=11, loc='left', fontweight='bold')
    ax_a.set_xlabel('Longitude (°E)', fontsize=13)
    ax_a.set_ylabel('Latitude (°N)', fontsize=13)
    ax_a.tick_params(labelsize=11)

    cbar_a = plt.colorbar(scatter_a, ax=ax_a, shrink=0.75, aspect=30, pad=0.02)
    cbar_a.ax.tick_params(labelsize=10)
    cbar_a.set_label('Days', rotation=270, labelpad=11, fontsize=13)
    cbar_a.set_ticks([1, 2, 3, 4, 5])

    # Panel (c): Trend Map [top-right]
    ax_c = fig.add_subplot(gs[0, 1])
    _draw_bangladesh_basemap(ax_c)

    if not nonsig_df.empty:
        ax_c.scatter(nonsig_df['lon'], nonsig_df['lat'],
                     c=nonsig_df['trend_per_year'],
                     s=45, cmap=trend_cmap,
                     vmin=-0.3, vmax=0.3,
                     edgecolors='black', linewidth=0.5,
                     alpha=0.5, zorder=3)

    if not sig_df.empty:
        ax_c.scatter(sig_df['lon'], sig_df['lat'],
                     c=sig_df['trend_per_year'],
                     s=120, cmap=trend_cmap,
                     vmin=-0.3, vmax=0.3,
                     edgecolors='black', linewidth=1.5,
                     alpha=1.0, zorder=4)

    texts_c = []
    for _, row in plot_df.iterrows():
        texts_c.append(ax_c.text(row['lon'], row['lat'], row['station'],
                                 fontsize=9.5, ha='center', va='center', zorder=5))
    adjust_text(texts_c, ax=ax_c,
                arrowprops=dict(arrowstyle='->', color='black', lw=0.5,
                                connectionstyle='arc3,rad=0.3'))

    ax_c.set_title('(c)', fontsize=14.5, pad=11, loc='left', fontweight='bold')
    ax_c.set_xlabel('Longitude (°E)', fontsize=13)
    ax_c.set_ylabel('Latitude (°N)', fontsize=13)
    ax_c.tick_params(labelsize=11)

    legend_elements = [
        Line2D([0], [0], marker='o', color='w',
               markerfacecolor='grey', markeredgecolor='black',
               markeredgewidth=1.5, markersize=8.5,
               label='Significant trend (p < 0.05)')
    ]
    ax_c.legend(handles=legend_elements, loc='lower right',
                fontsize=9.5, frameon=True, fancybox=True, shadow=True)

    dummy_c = ax_c.scatter([], [], c=[], cmap=trend_cmap, vmin=-0.3, vmax=0.3)
    cbar_c = plt.colorbar(dummy_c, ax=ax_c, shrink=0.75, aspect=30, pad=0.02)
    cbar_c.ax.tick_params(labelsize=10)
    cbar_c.set_label('Trend (days/year)', rotation=270, labelpad=12, fontsize=13)
    cbar_c.set_ticks([-0.2, -0.1, 0.0, 0.1, 0.2])
    cbar_c.mappable.set_clim(-0.2, 0.2)

    # Panel (b): Histogram [bottom-left]
    ax_b = fig.add_subplot(gs[1, 0])
    ax_b.set_facecolor('white')

    station_avg_intervals = [stat['avg_interval'] for stat in station_stats]
    bins        = np.arange(0, 7.5, 0.5)
    hist_counts, _ = np.histogram(station_avg_intervals, bins=bins)
    bin_centers = bins[:-1] + 0.25
    bar_colors  = [beautiful_cmap(i / max(len(bin_centers) - 1, 1))
                   for i in range(len(bin_centers))]

    ax_b.bar(bin_centers, hist_counts, width=0.4,
             color=bar_colors, edgecolor='black', linewidth=0.7, alpha=0.9)

    mean_interval = np.mean(station_avg_intervals)
    ax_b.axvline(mean_interval, color='red', linestyle='--', linewidth=1.8,
                 label=f'Mean: {mean_interval:.1f} days')

    ax_b.set_xlabel('Time Interval (days)', fontsize=13)
    ax_b.set_ylabel('Number of Stations', fontsize=13)
    ax_b.set_title('(b)', fontsize=14.5, pad=9, loc='left', fontweight='bold')
    ax_b.set_xticks([1, 2, 3, 4, 5, 6, 7])
    ax_b.set_xlim(0, 7)
    ax_b.set_ylim(0, max(hist_counts) * 1.18)
    ax_b.tick_params(labelsize=11)
    ax_b.legend(fontsize=12, frameon=True, fancybox=True, shadow=True)

    # Panel (d): Pie chart [bottom-right]
    ax_d = fig.add_subplot(gs[1, 1])
    ax_d.set_facecolor('white')

    trends   = [stat['trend_per_year'] for stat in station_stats]
    p_values = [stat['trend_p_value']  for stat in station_stats]

    categories = []
    for trend, p_val in zip(trends, p_values):
        if p_val < 0.05:
            categories.append('Sig. Decreasing' if trend < 0 else 'Sig. Increasing')
        else:
            if trend < 0:
                categories.append('Decreasing')
            elif trend > 0:
                categories.append('Increasing')
            else:
                categories.append('No-trend')

    category_counts = Counter(categories)
    colors_map = {
        'Sig. Decreasing': '#4169E1',
        'Decreasing':      '#87CEEB',
        'No-trend':        '#D3D3D3',
        'Increasing':      '#FFB3BA',
        'Sig. Increasing': '#FF6B6B',
    }

    labels     = list(category_counts.keys())
    sizes      = list(category_counts.values())
    pie_colors = [colors_map.get(lbl, '#D3D3D3') for lbl in labels]

    wedges, _ = ax_d.pie(sizes, labels=None, colors=pie_colors,
                         startangle=90, radius=0.9,
                         wedgeprops={'edgecolor': 'black', 'linewidth': 0.9})

    for wedge, size in zip(wedges, sizes):
        angle = (wedge.theta2 + wedge.theta1) / 2.0
        x = 0.6 * np.cos(np.radians(angle))
        y = 0.6 * np.sin(np.radians(angle))
        pct = (size / len(station_stats)) * 100
        ax_d.text(x, y, f'{pct:.1f}%', ha='center', va='center',
                  fontsize=13, fontweight='bold', color='black')

    bbox_props = dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8)
    for label, count, wedge in zip(labels, sizes, wedges):
        angle  = (wedge.theta2 + wedge.theta1) / 2.0
        radius = 1.07
        x = radius * np.cos(np.radians(angle))
        y = radius * np.sin(np.radians(angle))
        ax_d.text(x, y, f'{label}\n{count} stations',
                  ha='center', va='center', fontsize=12,
                  fontweight='normal', bbox=bbox_props)

    ax_d.set_title('(d)', fontsize=14.5, pad=9, loc='left', fontweight='bold')

    # Save PNG
    os.makedirs(OUT_DIR, exist_ok=True)
    png_path = f'{OUT_DIR}/Fig_3.png'
    plt.savefig(png_path, dpi=600, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    print(f'✓ Combined figure (PNG) saved → {png_path}')

    # Save TIFF from the same PNG
    save_as_tiff(png_path, dpi=600)

    plt.show()


# SAVE RESULTS
def save_results(station_stats, all_events):
    station_df = pd.DataFrame([{
        'Station':               stat['station'],
        'Average_Interval_days': stat['avg_interval'],
        'Total_Events':          stat['total_events'],
        'Trend_per_year':        stat['trend_per_year'],
        'Trend_P_value':         stat['trend_p_value'],
        'Trend_Significant':     stat['trend_significant'],
    } for stat in station_stats])
    station_df.to_csv(f'{OUT_DIR}/station_statistics.csv', index=False)

    events_df = pd.DataFrame(all_events)
    events_df.to_csv(f'{OUT_DIR}/consecutive_hw_hr_events.csv', index=False)

    summary = {
        'Total_Stations':                     len(station_stats),
        'Total_Consecutive_Events':           len(all_events),
        'Study_Period':                       '1991-2024',
        'Mean_Time_Interval_days':            np.mean([e['time_interval'] for e in all_events]),
        'Median_Time_Interval_days':          np.median([e['time_interval'] for e in all_events]),
        'Stations_with_Sig_Decreasing_Trend': sum(
            1 for s in station_stats if s['trend_per_year'] < 0 and s['trend_significant']),
        'Stations_with_Sig_Increasing_Trend': sum(
            1 for s in station_stats if s['trend_per_year'] > 0 and s['trend_significant']),
    }
    pd.DataFrame([summary]).to_csv(f'{OUT_DIR}/analysis_summary.csv', index=False)

    print("\nANALYSIS SUMMARY")
    print("=" * 50)
    for key, value in summary.items():
        print(f"  {key}: {value}")


# MAIN
def main():
    print("=" * 60)
    print("COMBINED FIGURE: CHW-HR Average Interval & Trend (4 panels)")
    print("=" * 60)

    os.makedirs(OUT_DIR, exist_ok=True)

    print("\nLoading data…")
    df = load_data()

    print(f"\nUsing fixed thresholds: Tmax >= {TEMP_THRESHOLD} °C, "
          f"Rainfall >= {RAIN_THRESHOLD} mm")

    print("\nAnalysing consecutive heatwave-heavy rain events…")
    station_stats, all_events = calculate_station_statistics(df)
    print(f"Found {len(all_events)} consecutive events across "
          f"{len(station_stats)} stations")

    print("\nCreating combined figure (4 panels)…")
    create_combined_figure(station_stats, all_events)

    print("\nSaving results…")
    save_results(station_stats, all_events)

    print("\n" + "=" * 60)
    print("COMPLETED!")
    print("=" * 60)
    print(f"✓ Combined figure saved → {OUT_DIR}/Fig_3.png and Fig_3.tiff")
    print(f"✓ CSV files saved       → {OUT_DIR}/")
    print(f"✓ Tmax threshold        : >= {TEMP_THRESHOLD} °C for >= 3 consecutive days")
    print(f"✓ Rainfall threshold    : >= {RAIN_THRESHOLD} mm")
    print("✓ Missing values cleaned → NaN")
    print("✓ Map style: Natural Earth (public domain, CC0)")
    print("=" * 60)


if __name__ == '__main__':
    main()