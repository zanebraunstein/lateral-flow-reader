"""
Plot each metric against hCG concentration with a non-parametric (LOWESS) curve.

    python3 plot_calibration.py                       # hcg_calibration_data.csv
    python3 plot_calibration.py my_table.csv

Writes calibration_density.png and calibration_rate.png. The x axis is hCG
concentration on a log10 scale; the y axis is the metric on a linear scale.
The curve is LOWESS (locally weighted regression): it follows the data's own
shape rather than assuming a formula, and is robust to a few outliers.
"""

import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

import fit_viral_load

SERIES = "#257de0"
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"

# Fraction of the points each local fit uses. Larger = smoother.
LOWESS_FRAC = 0.5
LOWESS_ITERATIONS = 2       # robustness passes that down-weight outliers

PLOTS = {
    "density": ("Density (T/C ratio)", "calibration_density.png", 1.0),
    "rate": ("Rate of change (T/C ratio per s, x10^4)", "calibration_rate.png", 1e4),
}

X_TICKS = [50, 75, 100, 150, 200, 300, 400, 500, 600, 800]


def lowess(x, y, grid, frac=LOWESS_FRAC, iterations=LOWESS_ITERATIONS):
    """Robust locally weighted linear regression of y on x, evaluated at grid."""
    n = x.size
    k = max(3, int(np.ceil(frac * n)))
    robust = np.ones(n)

    def local_fit(x0):
        d = np.abs(x - x0)
        h = max(np.sort(d)[k - 1], 1e-12)
        w = np.clip(1 - (d / h) ** 3, 0, None) ** 3 * robust
        sw = w.sum()
        xm, ym = (w * x).sum() / sw, (w * y).sum() / sw
        var = (w * (x - xm) ** 2).sum()
        slope = (w * (x - xm) * (y - ym)).sum() / var if var > 1e-12 else 0.0
        return ym + slope * (x0 - xm)

    for _ in range(iterations):
        resid = y - np.array([local_fit(v) for v in x])
        s = np.median(np.abs(resid))
        if s < 1e-12:
            break
        robust = np.clip(1 - (resid / (6 * s)) ** 2, 0, None) ** 2

    return np.array([local_fit(v) for v in grid])


def plot(metric, values, conc):
    label, path, scale = PLOTS[metric]
    ok = np.isfinite(values) & np.isfinite(conc) & (conc > 0)
    y, c = values[ok] * scale, conc[ok]
    lc = np.log10(c)

    grid = np.linspace(lc.min(), lc.max(), 200)
    # Neither metric can go negative; the local line can overshoot at an end
    # with few points (only one 50 test has a rate), so floor it at zero.
    curve = np.maximum(lowess(lc, y, grid), 0)

    fig, ax = plt.subplots(figsize=(8, 5.5), dpi=150)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=10)
    ax.set_xscale("log", base=10)
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)

    ax.plot(10 ** grid, curve, color=TEXT, linewidth=2, zorder=2)
    ax.scatter(c, y, s=55, color=SERIES, edgecolors="white", linewidths=1.5, zorder=3)

    ax.text(0.02, 0.96, "black line = LOWESS curve (non-parametric)",
            transform=ax.transAxes, ha="left", va="top", fontsize=10, color=TEXT)

    ax.xaxis.set_major_locator(FixedLocator(X_TICKS))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlim(c.min() / 1.12, c.max() * 1.12)
    ax.set_ylim(bottom=0)

    rho = np.corrcoef(np.argsort(np.argsort(c)), np.argsort(np.argsort(y)))[0, 1]
    name = label.split(" (")[0]
    ax.set_xlabel("hCG concentration (log10 scale)", color=TEXT, fontsize=11)
    ax.set_ylabel(label, color=TEXT, fontsize=11)
    ax.set_title(f"{name} vs hCG concentration", loc="left",
                 color=TEXT, fontsize=14, fontweight="bold", pad=26)
    ax.text(0, 1.02, f"{y.size} tests   Spearman correlation {rho:.2f}",
            transform=ax.transAxes, color=MUTED, fontsize=10)

    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print(f"wrote {path}")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    table = argv[0] if argv else "hcg_calibration_data.csv"
    samples, conc = fit_viral_load.collect_values(table)
    for metric in PLOTS:
        plot(metric, samples[metric], conc)
    return 0


if __name__ == "__main__":
    sys.exit(main())
