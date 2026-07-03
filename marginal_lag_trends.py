

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from pathlib import Path
from datetime import timedelta

warnings_ignored = True
import warnings
warnings.filterwarnings('ignore')
plt.style.use('default')
plt.rcParams['font.family'] = 'DejaVu Sans'

# USER SETTINGS - EDIT THESE
INPUT_PATH = "/content/drive/MyDrive/Paper_Revision_Percentile/Data/Merged_Weather_1991_2024_Mar_Apr_May.csv"
BASE_DIR   = "/content/drive/MyDrive/Journal_Requirments"
SUPP_DIR   = f"{BASE_DIR}/Supplementaey_1_2"          # single output folder (all files)

HW_TEMP_THRESHOLD = 36.0      # deg C
HW_MIN_DURATION   = 3         # consecutive days
HR_THRESHOLD      = 44.0      # mm/day
LAG_WINDOW        = 7         # days after HW termination (Part 1, fixed)
YEAR_START, YEAR_END = 1991, 2024

MISSING_PLACEHOLDERS = ["***", "**", "*", "", " ", "NA", "N/A", "na", "n/a"]

SAVE_DPI = 400                # resolution - unchanged from originals


# SHARED HELPER - save a figure as BOTH PNG and TIFF (same dpi)
def save_figure(fig, out_dir, filename_stem, dpi=SAVE_DPI):
    # Save fig as <stem>.png and <stem>.tiff (LZW compression) at the
    # same DPI, both cropped with bbox_inches='tight'.
    os.makedirs(out_dir, exist_ok=True)
    png_path  = os.path.join(out_dir, f"{filename_stem}.png")
    tiff_path = os.path.join(out_dir, f"{filename_stem}.tiff")

    fig.savefig(png_path, dpi=dpi, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    fig.savefig(tiff_path, dpi=dpi, bbox_inches="tight",
                facecolor="white", edgecolor="none",
                pil_kwargs={"compression": "tiff_lzw"})

    print(f"  PNG  saved -> {png_path}")
    print(f"  TIFF saved -> {tiff_path}")
    return png_path, tiff_path


# SHARED DATA LOADER (robust - handles both raw formats)
def load_data(filepath):
    try:
        df = pd.read_csv(filepath)
        if df.shape[1] == 1:
            df = pd.read_csv(filepath, sep="\t")
    except Exception:
        df = pd.read_csv(filepath, sep="\t")

    df.columns = [c.strip() for c in df.columns]

    rename_map = {}
    for c in df.columns:
        cl = c.lower()
        if "rain" in cl:
            rename_map[c] = "Rainfall"
        elif "maxt" in cl or "max t" in cl:
            rename_map[c] = "MaxT"
        elif "mint" in cl:
            rename_map[c] = "MinT"
        elif "humid" in cl:
            rename_map[c] = "Humidity"
        elif "date" in cl:
            rename_map[c] = "Date"
        elif "station" in cl:
            rename_map[c] = "Station"
    df = df.rename(columns=rename_map)

    df["Date"] = pd.to_datetime(df["Date"], dayfirst=False, errors="coerce")

    for col in ["MaxT", "Rainfall", "MinT", "Humidity"]:
        if col in df.columns:
            df[col] = df[col].replace(MISSING_PLACEHOLDERS, np.nan)
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["Year"] = df["Date"].dt.year
    df = df.dropna(subset=["Date", "Station"]).sort_values(["Station", "Date"]).reset_index(drop=True)
    return df


# PART 1 - POOLED OBSERVED HW / HR TREND (S1_Fig)

def identify_heatwaves_pooled(dates, maxt, threshold=HW_TEMP_THRESHOLD, min_duration=HW_MIN_DURATION):
    n = len(dates)
    maxt_vals = maxt.values
    valid = ~pd.isna(maxt_vals)
    is_hot = np.where(valid, maxt_vals >= threshold, False)

    hw_events = []
    i = 0
    while i < n:
        if is_hot[i]:
            j = i
            while (j + 1 < n and is_hot[j + 1]
                   and (dates.iloc[j + 1] - dates.iloc[j]).days == 1):
                j += 1
            duration = j - i + 1
            if duration >= min_duration:
                hw_events.append({
                    "start_date": dates.iloc[i],
                    "end_date": dates.iloc[j],
                    "duration": duration,
                })
            i = j + 1
        else:
            i += 1
    return hw_events


def identify_chw_hr_pooled(hw_events, hr_dates_sorted, lag_window=LAG_WINDOW):
    count = 0
    for hw in hw_events:
        t_end = hw["end_date"]
        window_start = t_end + pd.Timedelta(days=1)
        window_end = t_end + pd.Timedelta(days=lag_window)
        for d in hr_dates_sorted:
            if window_start <= d <= window_end:
                count += 1
                break
    return count


def build_annual_series_pooled(station_year_groups, hw_cache):
    years = list(range(YEAR_START, YEAR_END + 1))
    records = []

    for year in years:
        total_hw      = 0
        total_chw_hr  = 0
        total_hr_days = 0

        for (station, y), g in station_year_groups.items():
            if y != year:
                continue
            hw_events = hw_cache[(station, y)]
            rain_vals = g["Rainfall"].values
            valid     = ~pd.isna(rain_vals)
            hr_mask   = np.where(valid, rain_vals >= HR_THRESHOLD, False)
            hr_dates_sorted = sorted(g["Date"][hr_mask].tolist())

            total_hw      += len(hw_events)
            total_hr_days += int(hr_mask.sum())
            total_chw_hr  += identify_chw_hr_pooled(hw_events, hr_dates_sorted)

        prob = (total_chw_hr / total_hw * 100) if total_hw > 0 else np.nan
        records.append({
            "year":          year,
            "total_hw":      total_hw,
            "total_hr_days": total_hr_days,
            "total_chw_hr":  total_chw_hr,
            "probability":   prob,
        })

    return pd.DataFrame(records)


def fit_trend(series_df, x_col="year", y_col="probability"):
    valid = series_df.dropna(subset=[y_col])
    if len(valid) < 3:
        return None
    slope, intercept, r, p, se = stats.linregress(valid[x_col], valid[y_col])
    return {"slope": slope, "intercept": intercept, "r": r, "p": p, "se": se}


def create_fig_hw_hr_trends(annual_obs, hw_fit, hr_fit, out_dir):
    # S1_Fig - dimension reduced ~15% (10x6 -> 8.5x5.1), dpi unchanged
    hw_series = annual_obs[["year", "total_hw"]].dropna()
    hr_series = annual_obs[["year", "total_hr_days"]].dropna()
    trend_x   = np.array([YEAR_START, YEAR_END])

    fig, ax = plt.subplots(figsize=(8.5, 5.1), facecolor="white", dpi=SAVE_DPI)
    ax2 = ax.twinx()

    # HW - left axis (orange)
    ax.plot(hw_series["year"], hw_series["total_hw"],
            "o-", color="#e67e22", markersize=4.3, linewidth=1.1, alpha=0.85)
    hw_p_str = (f"p = {hw_fit['p']:.2f}, n.s."
                if hw_fit['p'] >= 0.05 else f"p = {hw_fit['p']:.3f}")
    hw_label = f"HW trend = {hw_fit['slope']:.2f} yr$^{{-1}}$ ({hw_p_str})"
    ax.plot(trend_x, hw_fit['slope'] * trend_x + hw_fit['intercept'],
            "--", color="#e67e22", linewidth=1.7, alpha=0.9)

    # HR - right axis (blue)
    ax2.plot(hr_series["year"], hr_series["total_hr_days"],
             "s-", color="#2980b9", markersize=4.3, linewidth=1.1, alpha=0.85)
    hr_p_str = (f"p = {hr_fit['p']:.2f}, n.s."
                if hr_fit['p'] >= 0.05 else f"p = {hr_fit['p']:.3f}")
    hr_label = f"HR trend = {hr_fit['slope']:.2f} yr$^{{-1}}$ ({hr_p_str})"
    ax2.plot(trend_x, hr_fit['slope'] * trend_x + hr_fit['intercept'],
             "--", color="#2980b9", linewidth=1.7, alpha=0.9)

    ax.set_xlabel("Year", fontsize=15)
    ax.set_ylabel("Total HW events / yr (Pooled)", fontsize=15, color="#e67e22")
    ax2.set_ylabel("Total HR days / yr (Pooled)", fontsize=15, color="#2980b9")
    ax.set_title("Marginal HW and HR frequency trends (1991-2024)", fontsize=15, pad=8.5)
    ax.tick_params(axis="y", labelcolor="#e67e22", labelsize=13.5)
    ax2.tick_params(axis="y", labelcolor="#2980b9", labelsize=13.5)
    ax.tick_params(axis="x", labelsize=13.5)
    ax.set_xlim(YEAR_START - 1, YEAR_END + 1)
    ax.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)

    handles = [
        plt.Line2D([0], [0], color="#e67e22", marker="o",
                   markersize=4.3, linewidth=1.1, label="Total HW events"),
        plt.Line2D([0], [0], color="#e67e22", linestyle="--",
                   linewidth=1.7, label=hw_label),
        plt.Line2D([0], [0], color="#2980b9", marker="s",
                   markersize=4.3, linewidth=1.1, label="Total HR days"),
        plt.Line2D([0], [0], color="#2980b9", linestyle="--",
                   linewidth=1.7, label=hr_label),
    ]
    ax.legend(handles=handles, fontsize=10, loc="lower left",
              bbox_to_anchor=(0.01, 0.01), borderaxespad=0.3,
              frameon=True, framealpha=0.95, edgecolor="#aaaaaa")

    plt.tight_layout(pad=2.1)

    # saved as S1_Fig.png and S1_Fig.tiff
    save_figure(fig, out_dir, "S1_Fig", dpi=SAVE_DPI)
    plt.show()
    plt.close(fig)


def run_part1(df, out_dir):
    print("\n" + "=" * 70)
    print("PART 1 - CHW-HR OBSERVED ANNUAL TREND ANALYSIS (Pooled)")
    print("=" * 70)

    df = df[(df["Year"] >= YEAR_START) & (df["Year"] <= YEAR_END)]
    print(f"  Rows: {len(df)}, Stations: {df['Station'].nunique()}, "
          f"Years: {df['Year'].min()}-{df['Year'].max()}")

    print("\nPre-computing HW events per (Station, Year)...")
    station_year_groups = {
        key: g.sort_values("Date").reset_index(drop=True)
        for key, g in df.groupby(["Station", "Year"])
    }
    hw_cache = {
        key: identify_heatwaves_pooled(g["Date"], g["MaxT"])
        for key, g in station_year_groups.items()
    }

    print("\nBuilding observed annual series (pooled across stations)...")
    annual_obs = build_annual_series_pooled(station_year_groups, hw_cache)

    hw_fit  = fit_trend(annual_obs, y_col="total_hw")
    hr_fit  = fit_trend(annual_obs, y_col="total_hr_days")
    chw_fit = fit_trend(annual_obs, y_col="probability")

    print(f"\n  HW  trend slope : {hw_fit['slope']:.4f} events/yr  (p = {hw_fit['p']:.4f})")
    print(f"  HR  trend slope : {hr_fit['slope']:.4f} days/yr    (p = {hr_fit['p']:.4f})")
    print(f"  CHW-HR prob slope: {chw_fit['slope']:.4f} %/yr       (p = {chw_fit['p']:.4f})")

    annual_obs.to_csv(os.path.join(out_dir, "Annual_series_observed.csv"), index=False)
    print(f"\nAnnual series CSV saved -> {out_dir}/Annual_series_observed.csv")

    print("\nBuilding S1_Fig...")
    create_fig_hw_hr_trends(annual_obs, hw_fit, hr_fit, out_dir)


# PART 2 - CHW-HR PROBABILITY BY MAX-INTERVAL (S2_Fig, 2x2 panel)

def identify_heatwaves_station(df, station, temp_threshold=HW_TEMP_THRESHOLD, min_duration=HW_MIN_DURATION):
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


def identify_heavy_rain_station(station_data, rain_threshold=HR_THRESHOLD):
    return station_data[station_data['rainfall'] >= rain_threshold].copy()


def analyze_hw_hr_relationship(df, station, max_interval=7):
    heatwaves, station_data = identify_heatwaves_station(df, station)
    heavy_rain_days          = identify_heavy_rain_station(station_data)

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


def calculate_probability_statistics(df, max_interval=7):
    stations = df['Station'].unique()

    all_consecutive       = []
    all_heatwaves_list    = []
    station_probabilities = []

    print(f"\nAnalysing station-wise probability (max_interval = {max_interval} day(s))...")
    for station in stations:
        consecutive, all_hw = analyze_hw_hr_relationship(df, station, max_interval=max_interval)

        all_consecutive.extend(consecutive)
        all_heatwaves_list.extend(all_hw)

        total_hw       = len(all_hw)
        consecutive_hw = len(consecutive)
        probability    = (consecutive_hw / total_hw * 100) if total_hw > 0 else 0

        station_probabilities.append({
            'station':            station,
            'total_heatwaves':    total_hw,
            'consecutive_events': consecutive_hw,
            'probability':        probability
        })

    return station_probabilities, all_consecutive, all_heatwaves_list


def calculate_annual_trend(all_consecutive, all_heatwaves):
    consecutive_df = pd.DataFrame(all_consecutive)
    heatwaves_df   = pd.DataFrame(all_heatwaves)

    years        = list(range(YEAR_START, YEAR_END + 1))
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

    valid = annual_df.dropna(subset=['probability'])
    valid = valid[valid['total_heatwaves'] > 0]

    slope, intercept, r_value, p_value, std_err = stats.linregress(
        valid['year'], valid['probability']
    )

    n          = len(valid)
    t_critical = stats.t.ppf(0.975, df=n - 2)
    ci_lower   = slope - t_critical * std_err
    ci_upper   = slope + t_critical * std_err

    return {
        'annual_df':        annual_df,
        'valid_df':         valid,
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


def create_figure_2x2_annual_trends(results_by_interval, out_dir):
    # S2_Fig - dimension reduced ~15% (18x14 -> 15.3x11.9), dpi unchanged
    intervals = sorted(results_by_interval.keys())   # [3, 5, 7, 8]
    panel_labels = ['(a)', '(b)', '(c)', '(d)']

    fig, axes = plt.subplots(2, 2, figsize=(15.3, 11.9), facecolor='white', dpi=SAVE_DPI)
    fig.patch.set_facecolor('white')

    for i, interval in enumerate(intervals):
        row = i // 2
        col = i  % 2
        ax  = axes[row][col]
        ax.set_facecolor('white')

        trend     = results_by_interval[interval]
        annual_df = trend['annual_df']
        valid_df  = trend['valid_df']
        slope     = trend['slope']
        intercept = trend['intercept']
        p_value   = trend['p_value']
        ci_lower  = trend['ci_lower']
        ci_upper  = trend['ci_upper']

        # Annual probability bars
        ax.bar(annual_df['year'], annual_df['probability'].fillna(0),
               color='#FF6B6B', alpha=0.5, edgecolor='none', width=0.8,
               label='Annual probability')

        # Annual data points
        ax.plot(valid_df['year'], valid_df['probability'], 'o',
                color='#FF6B6B', markersize=5, alpha=0.9, zorder=3)

        # Linear trend line
        trend_x = np.array([YEAR_START, YEAR_END])
        trend_y = slope * trend_x + intercept
        ax.plot(trend_x, trend_y, '-', color='#4682B4', linewidth=2.6,
                label=f'Trend: {slope:.2f}% yr-1', zorder=4)

        # 95% CI shading
        ci_y_lower = ci_lower * trend_x + intercept
        ci_y_upper = ci_upper * trend_x + intercept
        ax.fill_between(trend_x, ci_y_lower, ci_y_upper,
                        alpha=0.15, color='#4682B4', label='95% CI')

        # p-value annotation
        p_text  = f'p = {p_value:.3f}'
        p_color = 'lightgreen' if p_value < 0.05 else 'lightyellow'
        ax.text(0.90, 0.95, p_text, transform=ax.transAxes,
                fontsize=12, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.3', facecolor=p_color, alpha=0.8),
                verticalalignment='top', horizontalalignment='right')

        ax.set_xlabel('Year', fontsize=19)
        ax.set_ylabel('Probability (%)', fontsize=19)
        ax.set_title(f'{panel_labels[i]} Max interval = {interval} day(s)',
                     fontsize=15, pad=10)
        ax.set_xlim([1990, 2025])
        ax.set_ylim([0, 105])
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.set_yticklabels(['0', '20', '40', '60', '80', '100'])
        ax.legend(fontsize=13.5, loc='upper left', frameon=True, fancybox=True, shadow=True)
        ax.tick_params(labelsize=15)
        ax.axhline(y=0, color='black', linestyle='-', alpha=0.3)

    plt.tight_layout(pad=2.5)

    # saved as S2_Fig.png and S2_Fig.tiff
    save_figure(fig, out_dir, "S2_Fig", dpi=SAVE_DPI)
    plt.show()
    plt.close(fig)


def run_part2(df, out_dir):
    print("\n" + "=" * 70)
    print("PART 2 - ANNUAL PROBABILITY WITH CI - 3, 5, 7, 8-DAY INTERVALS")
    print("=" * 70)

    # local copy with column names expected by the station-level functions
    df2 = df.rename(columns={'MaxT': 'max_temp', 'Rainfall': 'rainfall'}).copy()

    intervals = [3, 5, 7, 8]
    results_by_interval = {}
    summary_rows = []

    for interval in intervals:
        print("\n" + "-" * 60)
        print(f"MAX INTERVAL = {interval} day(s)")
        print("-" * 60)

        station_probs, all_consecutive, all_heatwaves = calculate_probability_statistics(
            df2, max_interval=interval
        )

        total_hw            = len(all_heatwaves)
        total_consecutive   = len(all_consecutive)
        overall_probability = (total_consecutive / total_hw * 100) if total_hw > 0 else np.nan

        annual_trend = calculate_annual_trend(all_consecutive, all_heatwaves)
        results_by_interval[interval] = annual_trend

        summary_rows.append({
            'max_interval_days':     interval,
            'total_heatwaves':       total_hw,
            'consecutive_events':    total_consecutive,
            'overall_probability_%': round(overall_probability, 2),
            'slope_%_per_year':      round(annual_trend['slope'], 4),
            'slope_%_per_decade':    round(annual_trend['slope_per_decade'], 4),
            'ci_lower_%_per_yr':     round(annual_trend['ci_lower'], 4),
            'ci_upper_%_per_yr':     round(annual_trend['ci_upper'], 4),
            'p_value':               round(annual_trend['p_value'], 4),
            'r_squared':             round(annual_trend['r_squared'], 4),
            'significant':           'YES' if annual_trend['p_value'] < 0.05 else 'NO'
        })

    summary_df = pd.DataFrame(summary_rows)

    print("\n" + "=" * 60)
    print("SUMMARY TABLE - ANNUAL TREND BY MAX INTERVAL")
    print("=" * 60)
    print(summary_df.to_string(index=False))

    summary_df.to_csv(os.path.join(out_dir, "annual_trend_by_interval_summary_3_5_7_8.csv"), index=False)
    print(f"\nSummary CSV saved -> {out_dir}/annual_trend_by_interval_summary_3_5_7_8.csv")

    for interval in intervals:
        results_by_interval[interval]['annual_df'].to_csv(
            os.path.join(out_dir, f"annual_trend_{interval}day.csv"), index=False
        )

    print("\nCreating S2_Fig (2x2 Annual Trend Figure, 3/5/7/8-day intervals)...")
    create_figure_2x2_annual_trends(results_by_interval, out_dir)


# MAIN

def main():
    print("=" * 70)
    print("CHW-HR TREND ANALYSIS - MERGED (Part 1 + Part 2)")
    print(f"Output folder (PNG + TIFF + CSV): {SUPP_DIR}")
    print("=" * 70)

    os.makedirs(SUPP_DIR, exist_ok=True)

    print("\nLoading raw data...")
    df = load_data(INPUT_PATH)
    print(f"  Rows: {len(df)}, Stations: {df['Station'].nunique()}, "
          f"Years: {df['Year'].min()}-{df['Year'].max()}")

    run_part1(df, SUPP_DIR)
    run_part2(df, SUPP_DIR)

    print("\n" + "=" * 70)
    print("DONE - all figures (PNG + TIFF) and CSVs saved in:")
    print(f"  {SUPP_DIR}")
    print("  S1_Fig.png / S1_Fig.tiff")
    print("  S2_Fig.png / S2_Fig.tiff")
    print("=" * 70)


if __name__ == "__main__":
    main()