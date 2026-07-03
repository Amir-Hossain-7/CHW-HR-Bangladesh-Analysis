import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from scipy.interpolate import make_interp_spline
from matplotlib.gridspec import GridSpec
import warnings
import os

warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('default')

DATA_CSV = r'/content/drive/MyDrive/Paper_Revision_Percentile/Data/Merged_Weather_1991_2024_Mar_Apr_May.csv'

# Output folder changed as requested -> Journal_Requirments/Figure_2
OUT_DIR = r'/content/drive/MyDrive/Journal_Requirments/Figure_2'

# Missing-value placeholders treated as NaN before calculations
MISSING_PLACEHOLDERS = ["***", "**", "*", "", " ", "NA", "N/A", "na", "n/a"]


# Load and prepare data
def load_data():
    """Load and prepare the weather data"""
    df = pd.read_csv(DATA_CSV)
    df.columns = df.columns.str.strip()

    # Convert Date to datetime
    df['Date'] = pd.to_datetime(df['Date'])
    df['Year'] = df['Date'].dt.year
    df['Month'] = df['Date'].dt.month
    df['Day'] = df['Date'].dt.day

    # Rename columns for consistency
    df = df.rename(columns={'MaxT': 'max_temp', 'Rainfall (mm)': 'rainfall',
                             'Rainfall': 'rainfall', 'MinT': 'min_temp',
                             'Humidity (%)': 'humidity', 'Humidity': 'humidity'})

    # Clean '***' / other placeholders and convert to numeric
    for col in ['max_temp', 'min_temp', 'rainfall', 'humidity']:
        if col in df.columns:
            df[col] = df[col].replace(MISSING_PLACEHOLDERS, np.nan)
            df[col] = pd.to_numeric(df[col], errors='coerce')

    return df


def identify_heatwaves(df, station, temp_threshold=36, min_duration=3):
    """
    Identify heatwave events for a station
    Heatwave: Max temp >= 36°C for at least 3 consecutive days
    """
    station_data = df[df['Station'] == station].copy()
    station_data = station_data.sort_values('Date')

    # Mark days above threshold
    station_data['above_threshold'] = station_data['max_temp'] >= temp_threshold

    heatwaves = []
    current_hw = []

    for idx, row in station_data.iterrows():
        if row['above_threshold']:
            current_hw.append(idx)
        else:
            # End of potential heatwave
            if len(current_hw) >= min_duration:
                hw_data = station_data.loc[current_hw]
                heatwaves.append({
                    'start_date': hw_data['Date'].iloc[0],
                    'end_date': hw_data['Date'].iloc[-1],
                    'duration': len(current_hw),
                    'max_temp': hw_data['max_temp'].max(),
                    'indices': current_hw
                })
            current_hw = []

    # Check for heatwave at the end
    if len(current_hw) >= min_duration:
        hw_data = station_data.loc[current_hw]
        heatwaves.append({
            'start_date': hw_data['Date'].iloc[0],
            'end_date': hw_data['Date'].iloc[-1],
            'duration': len(current_hw),
            'max_temp': hw_data['max_temp'].max(),
            'indices': current_hw
        })

    return heatwaves, station_data


def identify_heavy_rain(station_data, rain_threshold=44):
    """
    Identify heavy rainfall events
    Heavy rain: >= 44mm in a day
    """
    heavy_rain_days = station_data[station_data['rainfall'] >= rain_threshold].copy()
    return heavy_rain_days


def find_consecutive_hw_hr_events(df, station, max_interval=7):
    """
    Find consecutive heatwave-heavy rain events
    """
    from datetime import timedelta

    heatwaves, station_data = identify_heatwaves(df, station)
    heavy_rain_days = identify_heavy_rain(station_data)

    consecutive_events = []

    for hw in heatwaves:
        hw_end_date = hw['end_date']

        # Look for heavy rain within 7 days after heatwave ends
        potential_rain = heavy_rain_days[
            (heavy_rain_days['Date'] > hw_end_date) &
            (heavy_rain_days['Date'] <= hw_end_date + timedelta(days=max_interval))
            ]

        if not potential_rain.empty:
            # Get the first heavy rain event after heatwave
            first_rain = potential_rain.iloc[0]
            time_interval = (first_rain['Date'] - hw_end_date).days

            consecutive_events.append({
                'station': station,
                'hw_start': hw['start_date'],
                'hw_end': hw_end_date,
                'hw_duration': hw['duration'],
                'hw_max_temp': hw['max_temp'],
                'rain_date': first_rain['Date'],
                'rainfall': first_rain['rainfall'],
                'time_interval': time_interval,
                'year': hw['start_date'].year
            })

    return consecutive_events


def calculate_station_statistics(df):
    """Calculate statistics for each station"""
    stations = df['Station'].unique()
    all_events = []

    for station in stations:
        events = find_consecutive_hw_hr_events(df, station)
        all_events.extend(events)

    return all_events


def classify_events(all_events):
    """Classify events into STEs, MTEs, and LTEs"""
    ste_count = 0  # 1-2 days
    mte_count = 0  # 3-4 days
    lte_count = 0  # 5-7 days

    for event in all_events:
        interval = event['time_interval']
        if 1 <= interval <= 2:
            ste_count += 1
        elif 3 <= interval <= 4:
            mte_count += 1
        elif 5 <= interval <= 7:
            lte_count += 1

    return ste_count, mte_count, lte_count


def create_combined_plot(all_events):
    """Create combined time series and ring chart plot (scaled-down, proportions preserved)"""

    # Calculate yearly averages for time series
    yearly_data = {}
    for event in all_events:
        year = event['year']
        if year not in yearly_data:
            yearly_data[year] = []
        yearly_data[year].append(event['time_interval'])

    years = sorted(yearly_data.keys())
    yearly_avg = [np.mean(yearly_data[year]) for year in years]

    # Calculate trend
    if len(years) > 1:
        slope, intercept, r_value, p_value, std_err = stats.linregress(years, yearly_avg)
        trend_line = [slope * year + intercept for year in years]

    # Create smooth curve using spline interpolation
    years_array = np.array(years)
    yearly_avg_array = np.array(yearly_avg)

    years_smooth = np.linspace(years_array.min(), years_array.max(), 300)
    spl = make_interp_spline(years_array, yearly_avg_array, k=3)
    yearly_avg_smooth = spl(years_smooth)

    # Classify events for ring chart
    ste_count, mte_count, lte_count = classify_events(all_events)
    total_events = ste_count + mte_count + lte_count

    # ── Reduced figure size (smaller pixel dimensions, smaller file size) ──
    fig = plt.figure(figsize=(9, 3.6), facecolor='white')
    fig.patch.set_facecolor('white')
    gs = GridSpec(1, 2, width_ratios=[2, 1], figure=fig)

    # ====== LEFT PLOT: Time Series ======
    ax1 = fig.add_subplot(gs[0])
    ax1.set_facecolor('white')

    ax1.plot(years_smooth, yearly_avg_smooth, '-', color='#000080',
             linewidth=1.6, zorder=2)

    ax1.plot(years, yearly_avg, 'o', color='#000080',
             markersize=4, zorder=3)

    if len(years) > 1:
        ax1.plot(years, trend_line, '--', color='#FF0000', linewidth=1.3,
                 label=f'Decreasing {- slope:.3f} days/year', zorder=1)

    ax1.set_ylim(bottom=0, top=max(yearly_avg) * 1.15)

    # Axis labels adjusted for smaller figure
    ax1.set_xlabel('Year', fontsize=10)
    ax1.set_ylabel('Average Time Interval (days)', fontsize=10)
    ax1.set_title('(a)', fontsize=10, pad=8, loc='center')

    x_ticks = list(range(1991, 2025, 3))
    ax1.set_xticks(x_ticks)
    ax1.set_xticklabels(x_ticks, rotation=0, fontsize=8)
    ax1.tick_params(labelsize=8, width=0.8, length=3.5)

    # Legend size adjusted for smaller figure
    ax1.legend(fontsize=8, frameon=True, fancybox=True, shadow=True,
               loc='upper right', bbox_to_anchor=(0.98, 0.98))

    ax1.fill_between(years_smooth, yearly_avg_smooth, alpha=0.35, color='#ADD8E6', zorder=0)

    ax1.grid(False)

    # ====== RIGHT PLOT: Ring Chart ======
    ax2 = fig.add_subplot(gs[1])
    ax2.set_facecolor('white')

    categories = ['(STEs)\n1-2 days',
                  '(MTEs)\n3-4 days',
                  '(LTEs)\n5-7 days']
    sizes = [ste_count, mte_count, lte_count]
    colors = ['#FF6B6B', '#FFD93D', '#6BCB77']

    wedges, texts = ax2.pie(sizes, labels=None, colors=colors,
                            startangle=90, radius=1.0,
                            wedgeprops={'edgecolor': 'black', 'linewidth': 1.2, 'width': 0.4})

    # Percentage labels (font reduced for smaller figure)
    for i, (wedge, size) in enumerate(zip(wedges, sizes)):
        angle = (wedge.theta2 + wedge.theta1) / 2.0
        x = 0.75 * np.cos(np.radians(angle))
        y = 0.75 * np.sin(np.radians(angle))
        percentage = (size / total_events) * 100
        if i == 2:
            y -= 0.15
        ax2.text(x, y, f'{percentage:.1f}%', ha='center', va='center',
                 fontsize=9, fontweight='bold', color='black')

    # Category label boxes (font reduced for smaller figure)
    bbox_props = dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.9,
                      edgecolor='black', linewidth=1.0)
    for i, (label, count, wedge) in enumerate(zip(categories, sizes, wedges)):
        angle = (wedge.theta2 + wedge.theta1) / 2.0
        x = 1.4 * np.cos(np.radians(angle))
        y = 1.4 * np.sin(np.radians(angle))

        ax2.text(x, y, f'{label}\n({count} events)',
                 ha='center', va='center', fontsize=8,
                 bbox=bbox_props)

    ax2.set_title('(b)', fontsize=10, pad=10, loc='center')

    ax2.text(0, 0, f'Total\n{total_events}\nEvents', ha='center', va='center',
             fontsize=9, fontweight='bold', color='black')

    plt.tight_layout(pad=1.6)

    # Make sure output folder exists
    os.makedirs(OUT_DIR, exist_ok=True)

    # dpi reduced 400 -> 300 (still journal-quality, smaller pixel dimensions)
    SAVE_DPI = 300

    # Save PNG version
    png_path = f'{OUT_DIR}/Fig_2.png'
    plt.savefig(png_path, dpi=SAVE_DPI, bbox_inches='tight', facecolor='white', edgecolor='none')

    # Save TIFF version with LZW compression (lossless, drastically smaller file size)
    tiff_path = f'{OUT_DIR}/Fig_2.tiff'
    plt.savefig(tiff_path, dpi=SAVE_DPI, bbox_inches='tight', facecolor='white', edgecolor='none',
                format='tiff', pil_kwargs={'compression': 'tiff_lzw'})

    plt.show()

    print(f'\n✓ PNG Figure saved  → {png_path}')
    print(f'✓ TIFF Figure saved → {tiff_path}')

    print("\n" + "=" * 60)
    print("EVENT CLASSIFICATION STATISTICS")
    print("=" * 60)
    print(f"Total Events: {total_events}")
    print(f"Short-Term Events (STEs, 1-2 days): {ste_count} ({ste_count / total_events * 100:.1f}%)")
    print(f"Medium-Term Events (MTEs, 3-4 days): {mte_count} ({mte_count / total_events * 100:.1f}%)")
    print(f"Long-Term Events (LTEs, 5-7 days): {lte_count} ({lte_count / total_events * 100:.1f}%)")
    print("=" * 60)

def main():
    """Main analysis function"""
    print("Loading data...")
    df = load_data()

    print("Analyzing consecutive heatwave-heavy rain events...")
    all_events = calculate_station_statistics(df)

    print(f"Found {len(all_events)} consecutive events")

    print("Creating high-resolution combined plot...")
    create_combined_plot(all_events)

    print(f"Analysis completed! Check '{OUT_DIR}' for high-resolution results.")


if __name__ == "__main__":
    main()