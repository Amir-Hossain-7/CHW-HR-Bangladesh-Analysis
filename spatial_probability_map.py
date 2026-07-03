import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import geopandas as gpd
from datetime import datetime, timedelta
import seaborn as sns
from scipy import stats
import warnings
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.ticker as ticker
from adjustText import adjust_text
import matplotlib.gridspec as gridspec
from PIL import Image
import os

Image.MAX_IMAGE_PIXELS = None  # decompression bomb fix for large 600 DPI figures

warnings.filterwarnings('ignore')
plt.style.use('default')

DATA_CSV      = r'/content/drive/MyDrive/Paper_Revision_Percentile/Data/Merged_Weather_1991_2024_Mar_Apr_May.csv'
NE_SHP        = r'/content/drive/MyDrive/Paper_Revision_Percentile/Data/ne_10m_admin_0_countries_bdg.shp'
OUT_DIR       = r'/content/drive/MyDrive/Journal_Requirments/Figure_1'

# Missing-value placeholders treated as NaN before percentile calculation
MISSING_PLACEHOLDERS = ["***", "**", "*", "", " ", "NA", "N/A", "na", "n/a"]


#  TIFF HELPER

def save_as_tiff(png_path, dpi=600):
    """Create a lossless LZW-compressed TIFF from an already-saved PNG,
    preserving DPI metadata."""
    tiff_path = png_path.rsplit('.png', 1)[0] + '.tiff'
    img = Image.open(png_path)
    if img.mode != 'RGB':
        img = img.convert('RGB')
    img.save(tiff_path, format='TIFF', compression='tiff_lzw', dpi=(dpi, dpi))
    print(f'✓ TIFF saved → {tiff_path}')


#  DATA LOADING

def load_data():
    """Load and prepare the weather data."""
    df = pd.read_csv(DATA_CSV)
    df.columns = df.columns.str.strip()
    df['Date']  = pd.to_datetime(df['Date'])
    df['Year']  = df['Date'].dt.year
    df['Month'] = df['Date'].dt.month
    df['Day']   = df['Date'].dt.day
    df = df.rename(columns={'MaxT': 'max_temp', 'Rainfall (mm)': 'rainfall',
                             'Rainfall': 'rainfall', 'MinT': 'min_temp',
                             'Humidity (%)': 'humidity', 'Humidity': 'humidity'})

    # Clean '***' / other placeholders and convert to numeric
    for col in ['max_temp', 'min_temp', 'rainfall', 'humidity']:
        if col in df.columns:
            df[col] = df[col].replace(MISSING_PLACEHOLDERS, np.nan)
            df[col] = pd.to_numeric(df[col], errors='coerce')

    return df


#  FIXED THRESHOLDS

# Heatwave: Tmax >= 36 deg C for >=3 consecutive days
# Heavy rainfall: Rainfall >= 44 mm
TEMP_THRESHOLD = 36
RAIN_THRESHOLD = 44


#  HEATWAVE & HEAVY-RAIN IDENTIFICATION

def identify_heatwaves(df, station, temp_threshold=TEMP_THRESHOLD, min_duration=3):
    """
    Identify heatwave events for a station.

    A heatwave day is a day on which Tmax exceeds (or equals) the fixed
    threshold (default 36 deg C), persisting for at least `min_duration`
    consecutive days.
    """
    station_data = df[df['Station'] == station].copy().sort_values('Date')
    station_data['above_threshold'] = station_data['max_temp'] >= temp_threshold

    heatwaves   = []
    current_hw  = []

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
                    'mean_temp':  hw_data['max_temp'].mean(),
                    'indices':    current_hw
                })
            current_hw = []

    if len(current_hw) >= min_duration:
        hw_data = station_data.loc[current_hw]
        heatwaves.append({
            'start_date': hw_data['Date'].iloc[0],
            'end_date':   hw_data['Date'].iloc[-1],
            'duration':   len(current_hw),
            'max_temp':   hw_data['max_temp'].max(),
            'mean_temp':  hw_data['max_temp'].mean(),
            'indices':    current_hw
        })

    return heatwaves, station_data


def identify_heavy_rain(station_data, rain_threshold=RAIN_THRESHOLD):
    """
    Identify heavy-rainfall events.

    A heavy-rainfall day is a day on which rainfall exceeds (or equals)
    the fixed threshold (default 44 mm).
    """
    return station_data[station_data['rainfall'] >= rain_threshold].copy()


#  HW → HR RELATIONSHIP

def analyze_hw_hr_relationship(df, station, max_interval=7):
    """Find consecutive HW-HR pairs for one station, using fixed
    Tmax and rainfall thresholds."""
    heatwaves, station_data = identify_heatwaves(df, station)
    heavy_rain_days          = identify_heavy_rain(station_data)

    consecutive_events = []
    all_heatwaves      = []

    for hw in heatwaves:
        hw_end_date = hw['end_date']
        all_heatwaves.append({
            'station':      station,
            'year':         hw['start_date'].year,
            'hw_start':     hw['start_date'],
            'hw_end':       hw_end_date,
            'hw_duration':  hw['duration'],
            'hw_max_temp':  hw['max_temp'],
            'hw_mean_temp': hw['mean_temp']
        })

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
                'hw_mean_temp':  hw['mean_temp'],
                'rain_date':     first_rain['Date'],
                'rainfall':      first_rain['rainfall'],
                'time_interval': time_interval,
                'year':          hw['start_date'].year
            })

    return consecutive_events, all_heatwaves


#  PROBABILITY STATISTICS (station-level)

def calculate_probability_statistics(df):
    """Calculate probability of heavy rainfall after heatwaves, per station,
    using fixed Tmax and rainfall thresholds."""
    stations = df['Station'].unique()

    all_consecutive      = []
    all_heatwaves_list   = []
    station_probabilities = []

    print("\nAnalysing station-wise probability…")
    for station in stations:
        consecutive, all_hw = analyze_hw_hr_relationship(df, station)

        all_consecutive.extend(consecutive)
        all_heatwaves_list.extend(all_hw)

        total_hw       = len(all_hw)
        consecutive_hw = len(consecutive)
        probability    = (consecutive_hw / total_hw * 100) if total_hw > 0 else 0

        station_probabilities.append({
            'station':           station,
            'total_heatwaves':   total_hw,
            'consecutive_events': consecutive_hw,
            'probability':       probability
        })

        print(f"  {station}: {consecutive_hw}/{total_hw} = {probability:.1f}%")

    return station_probabilities, all_consecutive, all_heatwaves_list


#  DECADAL TRENDS

def calculate_decadal_trends(all_consecutive, all_heatwaves):
    """Calculate decadal event counts and probabilities."""
    consecutive_df = pd.DataFrame(all_consecutive)
    heatwaves_df   = pd.DataFrame(all_heatwaves)

    decades = {
        '1991-2000': (1991, 2000),
        '2001-2010': (2001, 2010),
        '2011-2020': (2011, 2020),
        '2021-2024': (2021, 2024),
    }

    decadal_stats = []
    for decade_name, (start, end) in decades.items():
        decade_consecutive = consecutive_df[
            (consecutive_df['year'] >= start) & (consecutive_df['year'] <= end)
        ]
        decade_heatwaves = heatwaves_df[
            (heatwaves_df['year'] >= start) & (heatwaves_df['year'] <= end)
        ]

        total_hw       = len(decade_heatwaves)
        consecutive_hw = len(decade_consecutive)
        probability    = (consecutive_hw / total_hw * 100) if total_hw > 0 else 0

        decadal_stats.append({
            'decade':             decade_name,
            'total_heatwaves':    total_hw,
            'consecutive_events': consecutive_hw,
            'probability':        probability,
            'avg_interval':       decade_consecutive['time_interval'].mean()
                                  if len(decade_consecutive) > 0 else np.nan
        })

    return pd.DataFrame(decadal_stats)

#  ANNUAL TREND  – pooled method

def calculate_annual_trend(all_consecutive, all_heatwaves):
    """Calculate annual CHW-HR probability for each year (1991-2024) and run linear regression."""
    consecutive_df = pd.DataFrame(all_consecutive)
    heatwaves_df   = pd.DataFrame(all_heatwaves)

    years       = list(range(1991, 2025))
    annual_probs = []

    for year in years:
        year_hw     = heatwaves_df[heatwaves_df['year'] == year]
        year_consec = (consecutive_df[consecutive_df['year'] == year]
                       if len(consecutive_df) > 0 else pd.DataFrame())

        total_hw  = len(year_hw)
        consec_hw = len(year_consec)
        prob      = (consec_hw / total_hw * 100) if total_hw > 0 else np.nan

        annual_probs.append({
            'year':               year,
            'total_heatwaves':    total_hw,
            'consecutive_events': consec_hw,
            'probability':        prob
        })

    annual_df = pd.DataFrame(annual_probs)

    # Only use years with at least 1 heatwave for regression
    valid = annual_df.dropna(subset=['probability'])
    valid = valid[valid['total_heatwaves'] > 0]

    slope, intercept, r_value, p_value, std_err = stats.linregress(
        valid['year'], valid['probability']
    )

    # 95% confidence interval
    n          = len(valid)
    t_critical = stats.t.ppf(0.975, df=n - 2)
    ci_lower   = slope - t_critical * std_err
    ci_upper   = slope + t_critical * std_err

    return {
        'annual_df':        annual_df,
        'valid_df':         valid,
        'station_year_df':  pd.DataFrame(),   # empty; pooled method has no station×year breakdown
        'slope':            slope,
        'intercept':        intercept,
        'r_value':          r_value,
        'r_squared':        r_value ** 2,
        'p_value':          p_value,
        'std_err':          std_err,
        'ci_lower':         ci_lower,
        'ci_upper':         ci_upper,
        'slope_per_decade': slope * 10,
    }

#  MAP HELPERS  – Natural Earth (CC0 / public domain)

def load_natural_earth_map():
    """
    Load Bangladesh boundary from the Natural Earth shapefile.
    Falls back to an empty GeoDataFrame if the file is not found.

    Caption note: Base map data from Natural Earth (public domain,
    https://www.naturalearthdata.com).
    """
    try:
        world = gpd.read_file(NE_SHP)
        # Keep Bangladesh + immediate neighbours for context
        bangladesh = world[world['ADMIN'] == 'Bangladesh']
        neighbours = world[world['ADMIN'].isin(['India', 'Myanmar'])]
        return bangladesh, neighbours
    except Exception as e:
        print(f"  ⚠  Could not load Natural Earth shapefile: {e}")
        return None, None


def get_station_coordinates():
    """Longitude / latitude for all BMD stations."""
    return {
        'Barisal':    (90.33, 22.75), 'Bhola':       (90.65, 22.68),
        'Bogra':      (89.37, 24.85), 'Chandpur':    (90.70, 23.27),
        'Comilla':    (91.18, 23.43), 'Cox_Bazar':   (91.93, 21.43),
        'Dhaka':      (90.38, 23.77), 'Dinajpur':    (88.68, 25.65),
        'Faridpur':   (89.85, 23.60), 'Feni':        (91.42, 23.03),
        'Ishurdi':    (89.05, 24.13), 'Jessore':     (89.17, 23.18),
        'Khepupara':  (90.23, 21.98), 'Khulna':      (89.53, 22.78),
        'M.court':    (91.10, 22.87), 'Madaripur':   (90.18, 23.17),
        'Mongla':     (89.60, 22.33), 'Mymensingh':  (90.43, 24.72),
        'Patuakhali': (90.33, 22.33), 'Rajshahi':    (88.70, 24.37),
        'Rangamati':  (92.20, 22.53), 'Rangpur':     (89.23, 25.73),
        'Sandwip':    (91.43, 22.48), 'Satkhira':    (89.08, 22.72),
        'Sitakunda':  (91.70, 22.58), 'Srimangal':   (91.73, 24.30),
        'Sylhet':     (91.88, 24.90), 'Tangail':     (89.92, 24.25),
        'Chuadanga':  (88.87, 23.65), 'Sydpur':      (88.88, 25.78),
        'Kutubdia':   (91.85, 21.81), 'Teknaf':      (92.30, 20.86),
    }


def create_beautiful_colormap():
    """Dark-blue → red gradient colormap."""
    colors = [
        '#000080', '#0000FF', '#4169E1', '#87CEEB', '#E0FFFF',
        '#FFFACD', '#FFD700', '#FFA500', '#FF4500', '#FF0000',
        '#DC143C', '#8B0000',
    ]
    return LinearSegmentedColormap.from_list('beautiful_gradient', colors, N=256)


#  FIGURE 1  (map + bar chart + annual trend)

def create_figure_1_restructured(station_probs, decadal_stats, all_consecutive, annual_trend):
    """
    Three-panel Figure 1 (scaled-down version, proportions preserved):
      (a) Spatial distribution of CHW-HR probability on Natural Earth base map
      (b) Decadal grouped bar chart
      (c) Annual trend (station-averaged probability)
    """
    fig = plt.figure(figsize=(14, 9), facecolor='white', dpi=600)
    fig.patch.set_facecolor('white')

    gs = gridspec.GridSpec(
        2, 3, figure=fig,
        width_ratios=[1.8, 1.8, 2],
        height_ratios=[1, 1],
        hspace=0.3, wspace=0.2,
    )

    # ── Panel (a): Spatial map ──
    ax1 = fig.add_subplot(gs[:, 0:2])
    ax1.set_facecolor('#d6eaf8')

    bangladesh, neighbours = load_natural_earth_map()

    if neighbours is not None and not neighbours.empty:
        neighbours.plot(ax=ax1, color='#e8f5e9', edgecolor='#4a4a4a', linewidth=0.7)
    if bangladesh is not None and not bangladesh.empty:
        bangladesh.plot(ax=ax1, color='white', edgecolor='#2c2c2c', linewidth=0.9)

    ax1.set_xlim(87.8, 92.8)
    ax1.set_ylim(20.5, 26.7)

    station_coords = get_station_coordinates()
    beautiful_cmap = create_beautiful_colormap()

    plot_data = []
    for stat in station_probs:
        if stat['station'] in station_coords:
            lon, lat = station_coords[stat['station']]
            plot_data.append({
                'station':     stat['station'],
                'lon':         lon,
                'lat':         lat,
                'probability': stat['probability'],
            })
    plot_df = pd.DataFrame(plot_data)

    scatter = ax1.scatter(
        plot_df['lon'], plot_df['lat'],
        c=plot_df['probability'], s=65, cmap=beautiful_cmap,
        edgecolors='black', linewidth=0.7, vmin=0, vmax=60, zorder=5,
    )

    # Station labels with adjustText
    texts = []
    for _, row in plot_df.iterrows():
        texts.append(ax1.text(
            row['lon'], row['lat'], row['station'],
            fontsize=9, ha='center', va='center', zorder=6,
        ))
    adjust_text(
        texts, ax=ax1,
        arrowprops=dict(arrowstyle='->', color='black', lw=0.6,
                        connectionstyle='arc3,rad=0.3'),
    )

    # Geographical labels
    ax1.text(88.4, 23.0, 'I N D I A',           fontsize=9, fontweight='bold', color='#1a5276', ha='center')
    ax1.text(91.0, 25.5, 'I N D I A',           fontsize=9, fontweight='bold', color='#1a5276', ha='center')
    ax1.text(91.7, 23.8, 'I N D I A',           fontsize=9, fontweight='bold', color='#1a5276', ha='center')
    ax1.text(90.3, 21.0, 'B A Y  O F  B E N G A L',
             fontsize=10, fontweight='bold', color='#1a5276', ha='center')

    ax1.set_title('(a)', fontsize=14, pad=10)
    ax1.set_xlabel('Longitude (°E)', fontsize=13)
    ax1.set_ylabel('Latitude (°N)', fontsize=13)
    ax1.tick_params(labelsize=9)

    cbar = plt.colorbar(scatter, ax=ax1, shrink=0.9, aspect=30, pad=0.02)
    cbar.ax.tick_params(labelsize=8)
    cbar.set_label('Probability (%)', rotation=270, labelpad=14, fontsize=10)
    cbar.set_ticks([0, 10, 20, 30, 40, 50, 60])
    cbar.set_ticklabels(['0', '10', '20', '30', '40', '50', '60'])

    ax1.text(0.01, 0.01,
             'Base map: Natural Earth (public domain, naturalearthdata.com)',
             transform=ax1.transAxes, fontsize=6, color='grey',
             verticalalignment='bottom')

    # ── Panel (b): Decadal grouped bar chart ──
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.set_facecolor('white')

    x     = np.arange(len(decadal_stats))
    width = 0.35

    bars1 = ax2.bar(x - width / 2, decadal_stats['total_heatwaves'], width,
                    label='Total Heatwaves', color='#FF6B6B', alpha=0.8,
                    edgecolor='black', linewidth=0.8)
    bars2 = ax2.bar(x + width / 2, decadal_stats['consecutive_events'], width,
                    label='CHW-HR Events', color='#4ECDC4', alpha=0.8,
                    edgecolor='black', linewidth=0.8)

    max_h = max(decadal_stats['total_heatwaves'].max(),
                decadal_stats['consecutive_events'].max())
    ax2.set_ylim([0, max_h * 1.35])

    ax2.set_xlabel('Decade', fontsize=13)
    ax2.set_ylabel('Number of Events', fontsize=13)
    ax2.set_title('(b)', fontsize=14, pad=10)
    ax2.set_xticks(x)
    ax2.set_xticklabels(decadal_stats['decade'], rotation=15, fontsize=9)
    ax2.tick_params(labelsize=9)
    ax2.legend(fontsize=10, loc='upper right', frameon=True, fancybox=True, shadow=True)

    for bars in [bars1, bars2]:
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2., h,
                     f'{int(h)}', ha='center', va='bottom', fontsize=8)

    # ── Panel (c): Annual trend ──
    ax3 = fig.add_subplot(gs[1, 2])
    ax3.set_facecolor('white')

    annual_df = annual_trend['annual_df']
    valid_df  = annual_trend['valid_df']
    slope     = annual_trend['slope']
    intercept = annual_trend['intercept']
    p_value   = annual_trend['p_value']
    ci_lower  = annual_trend['ci_lower']
    ci_upper  = annual_trend['ci_upper']

    ax3.bar(annual_df['year'], annual_df['probability'].fillna(0),
            color='#FF6B6B', alpha=0.5, edgecolor='none', width=0.8,
            label='Annual probability')

    ax3.plot(valid_df['year'], valid_df['probability'], 'o',
             color='#FF6B6B', markersize=4, alpha=0.9, zorder=3)

    trend_x = np.array([1991, 2024])
    trend_y = slope * trend_x + intercept
    ax3.plot(trend_x, trend_y, '-', color='#4682B4', linewidth=2,
             label=f'Trend: {slope:.2f}% yr⁻¹', zorder=4)

    ci_y_lower = ci_lower * trend_x + intercept
    ci_y_upper = ci_upper * trend_x + intercept
    ax3.fill_between(trend_x, ci_y_lower, ci_y_upper,
                     alpha=0.15, color='#4682B4', label='95% CI')

    p_text  = 'p < 0.05' if p_value < 0.05 else f'p = {p_value:.3f}'
    p_color = 'lightgreen' if p_value < 0.05 else 'lightyellow'
    ax3.text(0.90, 0.95, p_text, transform=ax3.transAxes,
             fontsize=10, fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.3', facecolor=p_color, alpha=0.8),
             verticalalignment='top', horizontalalignment='right')

    ax3.set_xlabel('Year', fontsize=13)
    ax3.set_ylabel('Probability (%)', fontsize=13)
    ax3.set_title('(c)', fontsize=14, pad=10)
    ax3.set_xlim([1990, 2025])
    ax3.set_ylim([0, 105])
    ax3.set_yticks([0, 20, 40, 60, 80, 100])
    ax3.set_yticklabels(['0', '20', '40', '60', '80', '100'])
    ax3.legend(fontsize=9, loc='upper left', frameon=True, fancybox=True, shadow=True)
    ax3.tick_params(labelsize=9)
    ax3.axhline(y=0, color='black', linestyle='-', alpha=0.3)

    plt.tight_layout(pad=2.0)

    # save PNG
    os.makedirs(OUT_DIR, exist_ok=True)
    png_path = f'{OUT_DIR}/Fig_1.png'
    plt.savefig(png_path, dpi=600, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    print(f'✓ Figure 1 (PNG) saved → {png_path}')

    # save TIFF from the same PNG
    save_as_tiff(png_path, dpi=600)

    plt.show()


#Main

def main():
    print("=" * 60)
    print("FIGURE 1: Heatwave–Heavy Rainfall Relationship")
    print("=" * 60)

    print("\nLoading data…")
    df = load_data()

    print(f"\nUsing fixed thresholds: Tmax >= {TEMP_THRESHOLD} °C, "
          f"Rainfall >= {RAIN_THRESHOLD} mm")

    print("\nCalculating probability statistics…")
    station_probs, all_consecutive, all_heatwaves = calculate_probability_statistics(df)

    total_hw           = len(all_heatwaves)
    total_consecutive  = len(all_consecutive)
    overall_probability = (total_consecutive / total_hw * 100)

    print("\n" + "=" * 60)
    print("OVERALL STATISTICS")
    print("=" * 60)
    print(f"Total heatwave events  (1991-2024) : {total_hw}")
    print(f"Consecutive HW-HR events           : {total_consecutive}")
    print(f"Overall probability (pooled)       : {overall_probability:.1f}%")
    print(f"Average time interval              : "
          f"{np.mean([e['time_interval'] for e in all_consecutive]):.2f} days")

    print("\n" + "=" * 60)
    print("DECADAL TRENDS")
    print("=" * 60)
    decadal_stats = calculate_decadal_trends(all_consecutive, all_heatwaves)
    print(decadal_stats.to_string(index=False))

    print("\n" + "=" * 60)
    print("ANNUAL TREND ANALYSIS  [station-averaged probability]")
    print("  Method: p(year) = mean_station[ N_consec(s,y) / N_hw(s,y) ]")
    print("=" * 60)
    annual_trend = calculate_annual_trend(all_consecutive, all_heatwaves)
    print(f"Slope           : {annual_trend['slope']:.4f} % per year")
    print(f"Slope           : {annual_trend['slope_per_decade']:.4f} % per decade")
    print(f"95% CI of slope : [{annual_trend['ci_lower']:.4f}, {annual_trend['ci_upper']:.4f}] % per year")
    print(f"p-value         : {annual_trend['p_value']:.4f}")
    print(f"R²              : {annual_trend['r_squared']:.4f}")
    sig = "YES (p < 0.05)" if annual_trend['p_value'] < 0.05 else "NO (p ≥ 0.05)"
    print(f"Significant     : {sig}")

    print("\nCreating Figure 1 (Natural Earth base map)…")
    create_figure_1_restructured(station_probs, decadal_stats, all_consecutive, annual_trend)

    print("\nSaving CSVs…")
    os.makedirs(OUT_DIR, exist_ok=True)

    pd.DataFrame(station_probs).to_csv(
        f'{OUT_DIR}/station_probabilities.csv', index=False)
    decadal_stats.to_csv(
        f'{OUT_DIR}/decadal_statistics.csv', index=False)
    annual_trend['annual_df'].to_csv(
        f'{OUT_DIR}/annual_trend.csv', index=False)
    annual_trend['station_year_df'].to_csv(
        f'{OUT_DIR}/station_year_probabilities.csv', index=False)

    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETED!")
    print("=" * 60)
    print("\nKey changes from previous version:")
    print(f"✓ Heatwave criterion: Tmax >= {TEMP_THRESHOLD} °C for >=3 consecutive days")
    print(f"✓ Heavy rainfall criterion: Rainfall >= {RAIN_THRESHOLD} mm")
    print("✓ '***'/missing values cleaned and converted to NaN")
    print("✓ Annual trend: station-averaged probability (NOT pooled)")
    print("✓ Base map: Natural Earth SHP (CC0, public domain)")
    print("✓ Output saved as Fig_1.png and Fig_1.tiff in Journal_Requirments/Figure_1")


if __name__ == '__main__':
    main()