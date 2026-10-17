
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from scipy import stats

plt.rcParams.update({'font.family': 'DejaVu Sans'})

# ---------------------------------------------------------------- CONFIG ----
BASE_DIR = r'/content/drive/MyDrive/Paper_Revision'
OUT_DIR  = os.path.join(BASE_DIR, 'output')
EVENT_CSV = os.path.join(OUT_DIR, 'event_level_features.csv')
os.makedirs(OUT_DIR, exist_ok=True)

DPI = 400
RED, BLUE = '#d62728', '#1f77b4'

# MF scaling (CSV values are plotted as-is).
# CSV MF anomaly is assumed to be in g kg^-1 m s^-1 (q x 1000), which equals
# 1e-3 kg kg^-1 m s^-1, so the axis label uses "x10^-3 kg kg^-1 m s^-1"
# (consistent with the SI unit in Table 2). Keep MF_SCALE = 1.0.
# If the source script shows a different factor (e.g. x100), change the label
# exponent instead of rescaling the data.
MF_SCALE = 1.0

# panel order: (b) CIN, (c) T2M, (d) MF, (e) RH
PANELS = [
    ('cin', '(b)', r'$\Delta$CIN (J kg$^{-1}$)'),
    ('t2m', '(c)', r'$\Delta$T2M ($^\circ$C)'),
    ('mf',  '(d)', r'MF anomaly ($\times10^{-3}$ kg kg$^{-1}$ m s$^{-1}$)'),
    ('rh',  '(e)', r'RH anomaly (%)'),
]


# ------------------------------------------------- SAVE HELPER (PNG+TIFF) ---
def _save_fig(fig, name):
    png = os.path.join(OUT_DIR, f'{name}.png')
    tif = os.path.join(OUT_DIR, f'{name}.tiff')
    fig.savefig(png, dpi=DPI, bbox_inches='tight', facecolor='white')
    fig.savefig(tif, dpi=DPI, bbox_inches='tight', facecolor='white',
                format='tiff', pil_kwargs={'compression': 'tiff_lzw'})
    print(f'Saved: {png}\nSaved: {tif}')


# ------------------------------------------------------- SCHEMATIC (a) ------
def _rbox(ax, x, y, w, h, fc, ec='none', lw=0, rad=0.02, ls='-', z=1):
    p = FancyBboxPatch((x, y), w, h,
                       boxstyle=f'round,pad=0,rounding_size={rad}',
                       fc=fc, ec=ec, lw=lw, ls=ls, zorder=z,
                       mutation_aspect=1)
    ax.add_patch(p)
    return p


def _arrow(ax, x0, y0, x1, y1, lw=1.6):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>',
                                 mutation_scale=14, lw=lw, color='black',
                                 shrinkA=0, shrinkB=0, zorder=5))


def draw_schematic(ax):
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    ax.set_aspect('auto')
    ax.axis('off')

    # big pale-yellow background (ends at x=88; Heavy rainfall sits outside)
    _rbox(ax, 22, 1, 66, 38, '#fdf8e1', rad=2.5, z=0)

    # Heatwave (starts at far left)
    _rbox(ax, 0.5, 15, 15, 10, '#fbe3d6', rad=1.5)
    ax.text(8, 20, 'Heatwave', ha='center', va='center', fontsize=12)
    _arrow(ax, 16, 20, 23.5, 20)

    # ---- Energy branch (orange dashed)
    _rbox(ax, 24.5, 22.5, 45, 15, 'none', ec='#f28c28', lw=1.6, ls=(0, (4, 3)),
          rad=0.4, z=2)
    _rbox(ax, 26.5, 24.2, 24, 11.6, '#f4b183', rad=2.2, z=3)
    ax.text(38.5, 31.6, r'$\Delta$CIN ($-$)', ha='center', va='center', fontsize=11.5)
    ax.text(38.5, 27.6, r'$\Delta$T2M (+)', ha='center', va='center', fontsize=11.5)
    _arrow(ax, 51, 30, 55, 30)
    ax.text(62.5, 30, 'Energy\naccumulation\n(+)', ha='center', va='center',
            fontsize=10.5)

    # ---- Moisture branch (blue dashed)
    _rbox(ax, 24.5, 3.5, 45, 15, 'none', ec='#3a6fd8', lw=1.6, ls=(0, (4, 3)),
          rad=0.4, z=2)
    _rbox(ax, 26.5, 5.2, 24, 11.6, '#8faadc', rad=2.2, z=3)
    ax.text(38.5, 12.6, 'MF anomaly (+)', ha='center', va='center', fontsize=11.5)
    ax.text(38.5, 8.6, 'RH anomaly (+)', ha='center', va='center', fontsize=11.5)
    _arrow(ax, 51, 11, 55, 11)
    ax.text(62.5, 11, 'Moisture\naccumulation\n(+)', ha='center', va='center',
            fontsize=10.5)

    # ---- Time interval (inside yellow box)
    _rbox(ax, 74, 14.5, 12, 11, '#ffe699', rad=2.2, z=3)
    ax.text(80, 20, 'Time\nInterval\n($-$)', ha='center', va='center', fontsize=11.5)
    _arrow(ax, 68.5, 30, 74.5, 24.3)
    _arrow(ax, 68.5, 11, 74.5, 16.2)

    # ---- Heavy rainfall (outside yellow box)
    _arrow(ax, 86.5, 20, 89.5, 20)
    _rbox(ax, 90, 15, 9.8, 10, '#dbe3f4', rad=1.5, z=3)
    ax.text(94.9, 20, 'Heavy\nrainfall', ha='center', va='center', fontsize=11.5)

    ax.text(0.5, 38.5, '(a)', fontsize=13, va='top', ha='left')


# ---------------------------------------------------------- DENSITY (b-e) ---
def draw_density(ax, df, feat, tag, xlabel):
    ste = df.loc[df['event_class'] == 'STE', feat].dropna()
    lte = df.loc[df['event_class'] == 'LTE', feat].dropna()

    lo = min(ste.min(), lte.min())
    hi = max(ste.max(), lte.max())
    pad = 0.15 * (hi - lo)
    xs = np.linspace(lo - pad, hi + pad, 500)

    for vals, col, lab in ((lte, BLUE, 'LTEs'), (ste, RED, 'STEs')):
        if len(vals) > 1:
            kde = stats.gaussian_kde(vals)
            dens = kde(xs)
            ax.fill_between(xs, dens, color=col, alpha=0.18, lw=0)
            ax.plot(xs, dens, color=col, lw=2.2, label=lab)
            m = vals.mean()
            ax.plot([m, m], [0, kde(m)[0]], color=col, ls='--', lw=2.0)

    p = np.nan
    if len(ste) > 1 and len(lte) > 1:
        _, p = stats.mannwhitneyu(ste, lte, alternative='two-sided')

    ax.set_title(f'Mann-Whitney p = {p:.3g}' if pd.notna(p) else '', fontsize=10)
    ax.set_xlabel(xlabel, fontsize=10.5)
    ax.set_ylabel('Density', fontsize=10.5)
    ax.set_ylim(bottom=0)
    ax.legend(loc='upper right', fontsize=9.5, frameon=False)
    ax.text(0.03, 0.95, tag, transform=ax.transAxes, fontsize=13,
            va='top', ha='left')
    for s in ax.spines.values():
        s.set_linewidth(1.2)
    return p


# ------------------------------------------------------------------ MAIN ----
def main():
    df = pd.read_csv(EVENT_CSV)
    df['mf'] = df['mf'] * MF_SCALE
    print(df.groupby('event_class')['mf'].describe())

    fig = plt.figure(figsize=(10, 12), facecolor='white')

    # Top gridspec: schematic, starts from the far left edge of the figure
    gs_top = fig.add_gridspec(1, 1, left=0.005, right=0.995,
                              top=0.98, bottom=0.80)
    # Bottom gridspec: 2x2 density plots
    gs_bot = fig.add_gridspec(2, 2, hspace=0.36, wspace=0.28,
                              left=0.08, right=0.97, top=0.72, bottom=0.05)

    ax_a = fig.add_subplot(gs_top[0, 0])
    draw_schematic(ax_a)

    rows = []
    for k, (feat, tag, xl) in enumerate(PANELS):
        ax = fig.add_subplot(gs_bot[k // 2, k % 2])
        p = draw_density(ax, df, feat, tag, xl)
        rows.append({'feature': feat, 'p_value': p})

    _save_fig(fig, 'Fig_S14_mechanism')
    print(pd.DataFrame(rows))
    plt.show()


if __name__ == '__main__':
    main()