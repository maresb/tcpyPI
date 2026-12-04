"""Generate three-panel outflow comparisons, closed wind budgets, and the root plot."""

import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

BLUE, ORANGE, INK = "#246984", "#a34b26", "#193c47"


def frame(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=3, color="#8b9b9f", labelsize=9)
    ax.grid(color="#edf1f1", zorder=-10, linewidth=0.7)
    ax.set_axisbelow(True)


def pressure_temperature(out, a, b, finite, jump):
    for k, name, unit in [(4, "pressure", "hPa"), (3, "temperature", "K")]:
        x, y = a[:, k], b[:, k]
        limits = [
            min(x[finite].min(), y[finite].min()),
            max(x[finite].max(), y[finite].max()),
        ]
        pad = 0.035 * np.ptp(limits)
        low, high = limits[0] - pad, limits[1] + pad
        for difference in [False, True]:
            fig, axes = plt.subplots(1, 3, figsize=(11.7, 3.55), layout="constrained")
            ordinate = y - x if difference else y
            for ax, mask, title in zip(
                axes,
                (finite, jump, finite & ~jump),
                ("All finite pairs", "Outflow jumps", "Jumps excluded"),
            ):
                frame(ax)
                simple = mask & ~jump
                changed = mask & jump
                ax.scatter(
                    x[simple],
                    ordinate[simple],
                    s=2,
                    linewidths=0,
                    color=BLUE,
                    alpha=0.22,
                )
                ax.scatter(
                    x[changed],
                    ordinate[changed],
                    s=17,
                    linewidths=0.35,
                    edgecolors="white",
                    color=ORANGE,
                    zorder=3,
                )
                ax.set(
                    title=f"{title}  ·  {mask.sum():,}",
                    xlabel=f"Before ({unit})",
                    xlim=(low, high),
                )
                ax.title.set_fontsize(12)
                if difference:
                    v = ordinate[finite if np.any(changed) else mask]
                    pad = 0.065 * np.ptp(v)
                    ax.set_ylim(v.min() - pad, v.max() + pad)
                    if not np.any(changed):
                        ids = np.flatnonzero(mask)
                        for i, dy in [(ids[np.argmin(v)], 5), (ids[np.argmax(v)], -10)]:
                            ax.scatter(x[i], ordinate[i], s=15, color=INK, zorder=4)
                            ax.annotate(
                                str(i),
                                (x[i], ordinate[i]),
                                xytext=(5, dy),
                                textcoords="offset points",
                                fontsize=8,
                                color=INK,
                            )
                    ax.axhline(0, color="#879397", ls="--", lw=0.8)
                    ax.yaxis.set_major_locator(MaxNLocator(6))
                else:
                    ax.set_ylim(low, high)
                    ax.plot(
                        [low, high],
                        [low, high],
                        ls="--",
                        lw=0.8,
                        color="#879397",
                        zorder=1,
                    )
                    ax.set_aspect("equal", adjustable="box")
            axes[0].set_ylabel(
                ("After − before" if difference else "After") + f" ({unit})"
            )
            kind = "differences" if difference else "before and after"
            fig.suptitle(
                f"Outflow {name} {kind}", fontsize=15, weight="bold", color=INK
            )
            fig.savefig(
                out / f"{name}_{'differences' if difference else 'pairs'}.png", dpi=180
            )
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    out = parser.parse_args().output
    z = np.load(out / "paired.npz")
    a, b, h = z["old"], z["new"], z["fixed"]
    finite, j, ok = z["finite"], z["jump"], z["ok"]
    pressure_temperature(out, a, b, finite, j)
    # Exact, ordered counterfactual. Evaluate the new efficiency at the old energy.
    hybrid = 0.8 * np.sqrt(0.9 * b[:, 9] * np.maximum(0, a[:, 7] - a[:, 8]))
    for run in (a, b, h):
        np.testing.assert_allclose(
            run[ok, 0],
            0.8 * np.sqrt(0.9 * run[ok, 9] * np.maximum(0, run[ok, 7] - run[ok, 8])),
            atol=1.0e-10,
            rtol=0,
        )
    d = b - a
    ids = np.flatnonzero(ok & (abs(d[:, 0]) > 0.5))
    ids = ids[np.argsort(-abs(d[ids, 0]))]
    ix = z["strict_ids"]
    strict = z["strict1"] - z["strict0"]
    strictmap = dict(zip(ix, strict))
    with (out / "tail_replays.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            (
                "row UTC latitude longitude jump v_before v_after delta_v "
                "efficiency_part energy_part common_launch_v launch_response_v tight_delta_v "
                "delta_p common_launch_delta_p launch_response_p tight_delta_p "
                "delta_T common_launch_delta_T launch_response_T tight_delta_T "
                "launch_before launch_after iterations_before iterations_after"
            ).split()
        )
        for i in ix:
            dx = strictmap[i]
            writer.writerow(
                [
                    i,
                    str(np.datetime64(int(z["utc"][i]), "s")),
                    z["lat"][i],
                    z["lon"][i],
                    j[i],
                    a[i, 0],
                    b[i, 0],
                    d[i, 0],
                    hybrid[i] - a[i, 0],
                    b[i, 0] - hybrid[i],
                    h[i, 0] - a[i, 0],
                    b[i, 0] - h[i, 0],
                    dx[0],
                    *(
                        v
                        for k in (4, 3)
                        for v in (d[i, k], h[i, k] - a[i, k], b[i, k] - h[i, k], dx[k])
                    ),
                    a[i, 5],
                    b[i, 5],
                    a[i, 6],
                    b[i, 6],
                ]
            )
    with (out / "wind_table.tex").open("w") as f:
        print(r"\newcommand{\windrows}{%", file=f)
        for i in ids:
            print(
                f"{i} & {'switch' if j[i] else 'same'} & {a[i, 0]:.2f} & {b[i, 0]:.2f} & {d[i, 0]:+.3f} & {hybrid[i] - a[i, 0]:+.3f} & {b[i, 0] - hybrid[i]:+.3f} & {strictmap[i][0]:+.3f} "
                + r"\\",
                file=f,
            )
        print("}", file=f)
    r = np.genfromtxt(out / "root_curve.csv", names=True, delimiter=",")
    fig, ax = plt.subplots(figsize=(7.1, 2.7), layout="constrained")
    for mask, color, label in [
        (r["trial_pp"] < 998, ORANGE, "deep outflow"),
        (r["trial_pp"] > 998, BLUE, "shallow outflow"),
    ]:
        ax.plot(r["trial_pp"][mask], r["g"][mask], color=color, lw=2.3, label=label)
    ax.axhline(0, color="0.5", ls="--", lw=0.9)
    ax.axvline(998, ls=":", color="0.4")
    solutions = np.atleast_1d(
        np.genfromtxt(out / "root_points.csv", names=True, delimiter=",")
    )
    for entry in solutions:
        root = entry["trial_pp"]
        color = ORANGE if root < 998 else BLUE
        ax.scatter(root, 0, color=color, zorder=5)
        ax.annotate(
            f"{root:.3f}",
            (root, 0),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            color=color,
        )
    frame(ax)
    ax.set(xlabel="Trial pressure (hPa)", ylabel="F(p) − p (hPa)")
    ax.legend(frameon=False, loc="lower left", ncol=2)
    fig.savefig(out / "pressure_roots.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
