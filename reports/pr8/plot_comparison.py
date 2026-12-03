"""Plot default-outflow PI for paired ERA5 runs on the same ordered soundings.

Usage: python plot_comparison.py BEFORE.npz AFTER.npz OUTPUT.png

Inputs are archives from era5_analysis/compare/run_era5.py on the
era5-topology-analysis branch. For the published figure BEFORE is 693875f
and AFTER is b033b43, with the 569,478-column sample described in the note.
"""

import argparse

import numpy as np


def default_pi(filename):
    with np.load(filename) as run:
        # PI[column, source 0 = cape_star, (VMAX, PMIN, IFL, TO, OTL)]
        return run["PI"][:, 0, :]


def plot(before, after, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    if before.shape != after.shape:
        raise ValueError("Both runs must contain the same columns in the same order.")
    success = (before[:, 2] == 1) & (after[:, 2] == 1)
    # Common physical units in each column. The lower row expands the range
    # containing the bulk of the differences. The upper row shows every pair.
    variables = [
        (0, "Maximum wind", "m/s", (-0.05, 0.35), [0, 0.1, 0.2, 0.3]),
        (1, "Minimum pressure", "hPa", (-1.5, 0.1), [-1.5, -1, -0.5, 0]),
        (3, "Outflow temperature", "K", (-0.06, 0.06), [-0.06, 0, 0.06]),
        (4, "Outflow pressure", "hPa", (-1.6, 0.1), [-1.5, -1, -0.5, 0]),
    ]
    ink, blue, orange = "#183c48", "#206c89", "#b44920"
    fig, axes = plt.subplots(
        2, 4, figsize=(13.5, 7.0), sharex="col", gridspec_kw={"height_ratios": [1.65, 1]}
    )
    fig.subplots_adjust(left=0.07, right=0.98, top=0.76, bottom=0.20, wspace=0.31, hspace=0.16)
    fig.text(
        0.07,
        0.93,
        "Potential intensity before and after the log-pressure change",
        fontsize=21,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.07,
        0.88,
        "ERA5  ·  Saturated-parcel outflow (cape_star)  ·  "
        f"{len(before):,} soundings  ·  Merged #96 → revised #8",
        fontsize=11,
        color=ink,
    )
    for col, (field, name, unit, window, ticks) in enumerate(variables):
        keep = success & np.isfinite(before[:, field]) & np.isfinite(after[:, field])
        x, y = before[keep, field], after[keep, field]
        delta = y - x
        outside = (delta < window[0]) | (delta > window[1])
        paired, zoom = axes[:, col]
        low, high = min(x.min(), y.min()), max(x.max(), y.max())
        pad = 0.035 * (high - low)
        limits = low - pad, high + pad
        paired.plot(limits, limits, "--", color="#6c7577", linewidth=1)
        paired.scatter(x[~outside], y[~outside], s=2, linewidths=0, color=blue, alpha=0.25)
        paired.scatter(x[outside], y[outside], s=6, linewidths=0, color=orange, alpha=0.85)
        paired.set(xlim=limits, ylim=limits)
        paired.set_title(f"{name} ({unit})", loc="left", fontsize=12, weight="bold", color=ink)
        paired.text(
            0.035,
            0.93,
            f"{len(x):,} pairs",
            transform=paired.transAxes,
            fontsize=9,
            va="top",
            color=ink,
        )
        if field in (3, 4):
            extreme = np.argmax(np.abs(delta))
            paired.annotate(
                f"{delta[extreme]:+.1f} {unit}",
                xy=(x[extreme], y[extreme]),
                xytext=(-10, -17),
                textcoords="offset points",
                ha="right",
                color=orange,
                fontsize=8,
                arrowprops={"arrowstyle": "-", "color": orange, "lw": 0.8},
            )
        zoom.scatter(x[~outside], delta[~outside], s=2, linewidths=0, color=blue, alpha=0.16)
        zoom.axhline(0, linestyle="--", color="#6c7577", linewidth=0.8)
        zoom.set(ylim=window, yticks=ticks, xlabel=f"Before ({unit})")
        zoom.text(
            0,
            -0.49,
            f"Full Δ  {delta.min():+.2f} to {delta.max():+.2f} {unit}",
            transform=zoom.transAxes,
            fontsize=9,
            color=ink,
        )
        for ax in (paired, zoom):
            ax.set_axisbelow(True)
            ax.grid(color="#e0e6e8", linewidth=0.65)
            ax.spines[["top", "right"]].set_visible(False)
            for edge in ("left", "bottom"):
                ax.spines[edge].set_color("#9ca9ac")
            ax.tick_params(labelsize=9, length=3, color="#9ca9ac")
    axes[0, 0].set_ylabel("After")
    axes[1, 0].set_ylabel("After − before")
    handles = [
        Line2D([], [], linestyle="--", color="#6c7577", label="No change"),
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            color=orange,
            markersize=5,
            label="Outside the lower panel’s zoom range",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0.065, 0.017),
        ncol=2,
        frameon=False,
        fontsize=10,
    )
    fig.text(
        0.98,
        0.044,
        "Paired, finite outputs with PI flag 1 in both runs.",
        ha="right",
        fontsize=9,
        color=ink,
    )
    fig.savefig(output, dpi=210, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before")
    parser.add_argument("after")
    parser.add_argument("output")
    args = parser.parse_args()
    plot(default_pi(args.before), default_pi(args.after), args.output)
