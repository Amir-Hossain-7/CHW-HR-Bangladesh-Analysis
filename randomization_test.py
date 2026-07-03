# CHW-HR Trend-Disentangling Analysis: MULTI-WINDOW VERSION


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy import stats
from pathlib import Path

# USER SETTINGS - EDIT THESE
INPUT_PATH  = "/content/drive/MyDrive/Paper_Revision_Percentile/Data/Merged_Weather_1991_2024_Mar_Apr_May.csv"
BASE_DIR    = "/content/drive/MyDrive/Journal_Requirments"
OUTPUT_DIR  = f"{BASE_DIR}/Supplementaey_3"
FIG_DIR     = f"{BASE_DIR}/Supplementaey_3"

N_RANDOMIZATIONS = 1000
RANDOM_SEED = 42

HW_TEMP_THRESHOLD = 36.0      # deg C
HW_MIN_DURATION   = 3         # consecutive days
HR_THRESHOLD      = 44.0      # mm/day
YEAR_START, YEAR_END = 1991, 2024

LAG_WINDOWS_TO_TEST = [3, 5, 7, 8]   # days after HW termination to look for HR

MISSING_PLACEHOLDERS = ["***", "**", "*", "", " ", "NA", "N/A", "na", "n/a"]

SAVE_DPI = 400   # resolution - unchanged from original

plt.rcParams['font.family'] = 'DejaVu Sans'


# SHARED HELPER - save a figure as BOTH PNG and TIFF (same dpi)
def save_figure(fig, out_dir, filename_stem, dpi=SAVE_DPI):
    # Save fig as <stem>.png and <stem>.tiff (LZW compression) at the
    # same DPI, both cropped with bbox_inches='tight'.
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path  = out_dir / f"{filename_stem}.png"
    tiff_path = out_dir / f"{filename_stem}.tiff"

    fig.savefig(png_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(tiff_path, dpi=dpi, bbox_inches="tight", facecolor="white",
                pil_kwargs={"compression": "tiff_lzw"})

    print(f"  PNG  saved -> {png_path}")
    print(f"  TIFF saved -> {tiff_path}")
    return png_path, tiff_path


# 1) LOAD RAW DATA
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


# 2) HW IDENTIFICATION
def identify_heatwaves(dates, maxt, threshold=HW_TEMP_THRESHOLD, min_duration=HW_MIN_DURATION):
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


# 3) CHW-HR MATCHING
def identify_chw_hr(hw_events, hr_dates_sorted, lag_window):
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


# 4) OBSERVED ANNUAL SERIES
def build_annual_series(station_year_groups, hw_cache, lag_window):
    years = list(range(YEAR_START, YEAR_END + 1))
    records = []

    for year in years:
        total_hw = 0
        total_chw_hr = 0

        for (station, y), g in station_year_groups.items():
            if y != year:
                continue
            hw_events = hw_cache[(station, y)]
            rain_vals = g["Rainfall"].values
            valid = ~pd.isna(rain_vals)
            hr_mask = np.where(valid, rain_vals >= HR_THRESHOLD, False)
            hr_dates_sorted = sorted(g["Date"][hr_mask].tolist())

            total_hw += len(hw_events)
            total_chw_hr += identify_chw_hr(hw_events, hr_dates_sorted, lag_window)

        prob = (total_chw_hr / total_hw * 100) if total_hw > 0 else np.nan
        records.append({"year": year, "total_hw": total_hw, "probability": prob})

    return pd.DataFrame(records)


def fit_trend(annual_df, value_col="probability"):
    valid = annual_df.dropna(subset=[value_col])
    if "total_hw" in valid.columns:
        valid = valid[valid["total_hw"] > 0]
    if len(valid) < 3:
        return np.nan, np.nan
    slope, intercept, r, p, se = stats.linregress(valid["year"], valid[value_col])
    return slope, p


# 5) RANDOMIZATION REPLICATE
def build_annual_series_shuffled(station_year_groups, hw_cache, lag_window, rng):
    years = list(range(YEAR_START, YEAR_END + 1))
    records = []

    for year in years:
        total_hw = 0
        total_chw_hr = 0

        for (station, y), g in station_year_groups.items():
            if y != year:
                continue
            hw_events = hw_cache[(station, y)]
            n = len(g)
            if n == 0:
                total_hw += len(hw_events)
                continue

            rain_vals = g["Rainfall"].values
            rain_vals = np.nan_to_num(rain_vals, nan=-9999)
            shift = rng.integers(1, n) if n > 1 else 0
            shuffled_rain = np.roll(rain_vals, shift)
            hr_mask_shuf = (shuffled_rain >= HR_THRESHOLD)
            hr_dates_shuf = sorted(pd.Timestamp(d) for d in g["Date"].values[hr_mask_shuf])

            total_hw += len(hw_events)
            total_chw_hr += identify_chw_hr(hw_events, hr_dates_shuf, lag_window)

        prob = (total_chw_hr / total_hw * 100) if total_hw > 0 else np.nan
        records.append({"year": year, "total_hw": total_hw, "probability": prob})

    return pd.DataFrame(records)


# 6) RUN ONE FULL DISENTANGLING TEST FOR A SINGLE WINDOW
def run_one_window(lag_window, station_year_groups, hw_cache, rng):
    print(f"\nLAG WINDOW = {lag_window} day(s)")

    annual_obs = build_annual_series(station_year_groups, hw_cache, lag_window)
    obs_slope, obs_lin_p = fit_trend(annual_obs, "probability")
    print(f"  Observed slope = {obs_slope:.4f} %/yr  (OLS p = {obs_lin_p:.4f})")

    null_slopes = np.zeros(N_RANDOMIZATIONS)
    for k in range(N_RANDOMIZATIONS):
        annual_null = build_annual_series_shuffled(station_year_groups, hw_cache, lag_window, rng)
        slope, _ = fit_trend(annual_null, "probability")
        null_slopes[k] = slope
        if (k + 1) % 250 == 0:
            print(f"    ...{k + 1}/{N_RANDOMIZATIONS} replicates done")

    null_slopes = null_slopes[~np.isnan(null_slopes)]
    null_mean = null_slopes.mean()
    null_std = null_slopes.std()

    p_one_sided = (np.sum(null_slopes >= obs_slope) + 1) / (len(null_slopes) + 1)
    p_two_sided = (
        np.sum(np.abs(null_slopes - null_mean) >= np.abs(obs_slope - null_mean)) + 1
    ) / (len(null_slopes) + 1)

    print(f"  Null mean = {null_mean:.4f}, std = {null_std:.4f}")
    print(f"  Randomization p (one-sided) = {p_one_sided:.4f}")
    print(f"  Randomization p (two-sided) = {p_two_sided:.4f}")

    return {
        "lag_window": lag_window,
        "obs_slope": obs_slope,
        "obs_ols_p": obs_lin_p,
        "null_mean": null_mean,
        "null_std": null_std,
        "randomization_p_one_sided": p_one_sided,
        "randomization_p_two_sided": p_two_sided,
        "n_randomizations": len(null_slopes),
        "null_slopes": null_slopes,   # kept for plotting only
    }


# 7) MAIN PIPELINE
def main():
    outdir = Path(OUTPUT_DIR)
    outdir.mkdir(parents=True, exist_ok=True)
    fig_dir = Path(FIG_DIR)
    fig_dir.mkdir(parents=True, exist_ok=True)

    print("Loading raw data...")
    df = load_data(INPUT_PATH)
    df = df[(df["Year"] >= YEAR_START) & (df["Year"] <= YEAR_END)]
    print(f"  Rows: {len(df)}, Stations: {df['Station'].nunique()}, "
          f"Years: {df['Year'].min()}-{df['Year'].max()}")

    print("\nPre-computing HW events per (Station, Year) "
          "[reused identically across all windows and randomization replicates]...")
    station_year_groups = {
        key: g.sort_values("Date").reset_index(drop=True)
        for key, g in df.groupby(["Station", "Year"])
    }
    hw_cache = {
        key: identify_heatwaves(g["Date"], g["MaxT"])
        for key, g in station_year_groups.items()
    }

    rng = np.random.default_rng(RANDOM_SEED)

    results = []
    for w in LAG_WINDOWS_TO_TEST:
        res = run_one_window(w, station_year_groups, hw_cache, rng)
        results.append(res)

    # Save summary table (without the raw null_slopes array)
    summary_rows = [{k: v for k, v in r.items() if k != "null_slopes"} for r in results]
    summary_df = pd.DataFrame(summary_rows)
    summary_path = outdir / "window_randomization_summary_3_5_7_8.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"\nSaved summary table to: {summary_path}")
    print(summary_df.to_string(index=False))

    # Save full null distributions too
    for r in results:
        pd.DataFrame({"null_slope": r["null_slopes"]}).to_csv(
            outdir / f"Null_slopes_window{r['lag_window']}d.csv", index=False
        )

    # 8) FIGURE: 2x2 layout - one panel per window (3, 5, 7, 8 days)
    fig, axes = plt.subplots(2, 2, figsize=(13, 11),
                              facecolor="white", dpi=SAVE_DPI)
    axes = axes.flatten()

    letters = ['a', 'b', 'c', 'd']
    for idx, r in enumerate(results):
        ax = axes[idx]
        null_slopes = r["null_slopes"]
        obs_slope = r["obs_slope"]
        null_mean = r["null_mean"]
        p_two = r["randomization_p_two_sided"]

        ax.hist(null_slopes, bins=30, color="#95a5a6", alpha=0.8,
                edgecolor="black", linewidth=0.5)
        ax.axvline(obs_slope, color="#c0392b", linestyle="--", linewidth=2.2)
        ax.axvline(null_mean, color="#2c3e50", linestyle=":", linewidth=1.8)

        hist_patch = Patch(facecolor="#95a5a6", edgecolor="black", alpha=0.8,
                            label=f"Null slopes (n={r['n_randomizations']})")
        obs_line = plt.Line2D([0], [0], color="#c0392b", linestyle="--",
                               linewidth=2.2, label=f"Observed = {obs_slope:.3f}% yr$^{{-1}}$")
        null_line = plt.Line2D([0], [0], color="#2c3e50", linestyle=":",
                                linewidth=1.8, label=f"Null mean = {null_mean:.3f}% yr$^{{-1}}$")
        ax.legend(handles=[hist_patch, obs_line, null_line],
                  fontsize=9, loc="upper left", frameon=True, framealpha=0.95)

        p_text = f"Randomization p = {p_two:.3f}" if p_two >= 0.001 else "Randomization p < 0.001"
        box_color = "lightgreen" if p_two < 0.05 else "#fdf6b2"
        edge_color = "#2ecc71" if p_two < 0.05 else "#d4ac0d"
        ax.text(0.97, 0.05, p_text, transform=ax.transAxes,
                 fontsize=13, fontweight="bold", ha="right", va="bottom",
                 bbox=dict(boxstyle="round,pad=0.3", facecolor=box_color,
                           alpha=0.9, edgecolor=edge_color, linewidth=1.1))

        ax.set_xlabel("Trend slope (% yr$^{-1}$)", fontsize=13)
        ax.set_ylabel("Frequency", fontsize=13)
        ax.set_title(f"({letters[idx]}) Lag window = {r['lag_window']} day(s)",
                     fontsize=13)
        ax.tick_params(labelsize=11)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout(pad=2.0)

    # saved as S3_Fig.png and S3_Fig.tiff
    save_figure(fig, fig_dir, "S3_Fig", dpi=SAVE_DPI)
    plt.show()
    plt.close(fig)

    return summary_df, results


if __name__ == "__main__":
    summary_df, results = main()