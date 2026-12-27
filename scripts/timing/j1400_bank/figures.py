"""Redraw the four figures from the saved measurements without TEMPO2."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import common

ROOT = Path(__file__).resolve().parents[3]
FIGURES = ROOT / "articles/orbital-bank-sensitivity/figures"
J0437 = ROOT / "scripts/timing/binary_model"

BLUE, ORANGE, AQUA = "#2368ac", "#d65b22", "#008474"
TEXT, SECONDARY, GRID = "#191919", "#666666", "#e6e6e6"


def style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "text.color": TEXT,
            "axes.labelcolor": TEXT,
            "axes.edgecolor": SECONDARY,
            "xtick.color": SECONDARY,
            "ytick.color": SECONDARY,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "lines.linewidth": 2.0,
            "lines.solid_capstyle": "round",
            "savefig.facecolor": "white",
        }
    )


def sensitivity(out):
    """Compare the two populations at the same three false-alarm probabilities."""
    data = json.loads((common.RESULTS / "conditional.json").read_text())
    rows = data["free"]["summary"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    colors = [BLUE, ORANGE]
    labels = ["Best-fit template", "Bank of 12"]
    x = np.arange(3)
    for ax, prefix, title in zip(axes, ["", "tail_"],
                                 ["All drawn orbits", "5% with greatest best-fit loss"]):
        for i, method in enumerate(["central", "bank"]):
            values = [rows[k][prefix + method + "_ratio"] for k in ("0.01", "0.0001", "1e-08")]
            extra = np.array([100*(row["mean"]-1) for row in values])
            locs = x + (i - 0.5)*0.38
            bars = ax.bar(locs, extra, width=0.34, color=colors[i], label=labels[i], zorder=3)
            ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=11)
        ax.set_title(title, fontsize=13, pad=10)
        ax.set_xticks(x, ["$10^{-2}$", "$10^{-4}$", "$10^{-8}$"], fontsize=12)
        ax.set_xlabel("False-alarm probability", labelpad=5)
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, 12)
        ax.set_yticks(range(0, 13, 3), [f"{i}%" for i in range(0, 13, 3)])
        ax.set_xlim(-0.56, 2.56)
    axes[0].set_ylabel("Extra amplitude for 95% detection", labelpad=6)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2,
               fontsize=12, frameon=False, bbox_to_anchor=(0.53, 1.02))
    fig.subplots_adjust(left=0.09, right=0.99, bottom=0.16, top=0.80, wspace=0.08)
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"wrote {out}")


def j0437_loss_curves(out):
    data = json.loads((J0437 / "loss_curves.json").read_text())
    shift = np.array(data["shift"])
    loss = {k: np.array(v) for k, v in data["power_loss"].items()}
    curves = [
        ("period alone", BLUE, "Period alone", "center"),
        (
            "period and periastron advance together",
            ORANGE,
            "Period and periastron\nadvance together",
            "bottom",
        ),
        (
            "most probable joint change given the period",
            AQUA,
            "All ten parameters,\nfollowing the covariance",
            "top",
        ),
    ]
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    floor = 1e-13
    for key, colour, label, align in curves:
        y = np.where(loss[key] > floor, loss[key], np.nan)
        ax.plot(shift, y, color=colour)
        ax.annotate(
            label,
            (shift[-1], loss[key][-1]),
            xytext=(8, {"center": 0, "bottom": -4, "top": 4}[align]),
            textcoords="offset points",
            va=align,
            fontsize=10,
            color=TEXT,
        )
    ax.set_yscale("log")
    ax.set_ylim(floor, 3)
    ax.set_xlim(-3, 3)
    ax.set_xlabel("Change in orbital period (standard deviations of the timing fit)")
    ax.set_ylabel("Fraction of coherent power lost")
    ax.set_yticks([1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1])
    ax.grid(axis="x", visible=False)
    fig.subplots_adjust(left=0.11, right=0.72, bottom=0.14, top=0.96)
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"wrote {out}")


def j1400_bank(out):

    draws = np.load(common.RESULTS / "placement_draws.npz")
    later = json.loads((common.RESULTS / "later_orbit.json").read_text())
    scale = np.sqrt(common.EIGENVALUES[:2])
    radius = common.RADIUS
    allowance = 0.03
    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1.75, 1]}
    )
    for axis in (ax, bx):
        axis.tick_params(labelsize=12)
        axis.xaxis.label.set_size(13)
        axis.yaxis.label.set_size(13)

    # Left: the region and the templates in the two leading directions.
    u = draws["v"] * scale
    ax.scatter(u[:, 0], u[:, 1], s=3, color="#b8b8b8", linewidths=0, zorder=1)
    angle = np.linspace(0, 2 * np.pi, 400)
    ax.plot(
        radius * scale[0] * np.cos(angle),
        radius * scale[1] * np.sin(angle),
        color=SECONDARY,
        lw=1.5,
        ls=(0, (6, 4)),
        zorder=2,
    )
    templates = common.BANK_COORDINATES[:, :2] * scale
    for x, y in templates:
        ax.add_patch(
            plt.Circle(
                (x, y), np.sqrt(allowance), facecolor=ORANGE, alpha=0.07, lw=0, zorder=2
            )
        )
    ax.scatter(
        templates[:, 0],
        templates[:, 1],
        s=70,
        color=ORANGE,
        edgecolors="white",
        linewidths=1.5,
        zorder=4,
        label="12 templates",
    )
    ax.scatter(
        [0], [0], s=90, marker="P", color=BLUE, edgecolors="white", linewidths=1.5,
        zorder=5, label="LOFAR best fit",
    )
    nancay = np.array(later["nancay_orbit"]["coordinates_v"][:2]) * scale
    ax.scatter(
        [nancay[0]], [nancay[1]], s=90, marker="D", color=AQUA, edgecolors="white",
        linewidths=1.5, zorder=5, label="Later Nançay orbit",
    )
    ax.scatter([], [], s=12, color="#b8b8b8", label="Orbits drawn from the timing errors")
    ax.plot([], [], color=SECONDARY, lw=1.5, ls=(0, (6, 4)), label="Projected 95% region")
    ax.set_aspect("equal")
    ax.set_xlim(-0.98, 0.98)
    ax.set_ylim(-0.42, 0.72)
    ax.set_xlabel("Phase difference from the best fit along direction 1 (rad, rms)")
    ax.set_ylabel("Along direction 2 (rad, rms)")
    ax.grid(False)
    ax.legend(loc="upper left", ncol=2, frameon=False, fontsize=11, columnspacing=1.0,
              handletextpad=0.3, borderaxespad=0.2)

    # Right: fraction of the drawn orbits losing less than a given amount.
    count = len(draws["central_loss"])
    fraction = np.arange(1, count + 1) / count
    for key, colour, label, where in [
        ("central_loss", BLUE, "Best-fit\ntemplate alone", (0.042, 0.36)),
        ("bank_loss", ORANGE, "Bank of 12", (0.00042, 0.62)),
    ]:
        bx.plot(np.sort(draws[key]), fraction, color=colour)
        bx.text(*where, label, fontsize=12, color=TEXT, va="center")
    bx.axvline(allowance, color=SECONDARY, lw=1.5, ls=(0, (6, 4)))
    bx.text(allowance * 1.12, 0.04, "3% allowance", fontsize=11, color=SECONDARY)
    bx.set_xscale("log")
    bx.set_xlim(3e-4, 1.0)
    bx.set_ylim(0, 1)
    bx.set_xticks([1e-3, 1e-2, 1e-1], ["0.1%", "1%", "10%"])
    bx.set_xlabel("Coherent power lost")
    bx.set_ylabel("Fraction of drawn orbits losing less")
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.16, top=0.97, wspace=0.27)
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"wrote {out}")


def j1400_scaled_errors(out):
    data = json.loads((common.RESULTS / "scaled_errors.json").read_text())
    scales = data["scales"]
    factor = np.array([case["error_scale_factor"] for case in scales])
    crossing = data["smallest_scale_where_bank_beats_central_template_at_95_percent_detection"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), sharey=True)
    panels = [("1e-2", "False-alarm probability $10^{-2}$"), ("1e-4", "False-alarm probability $10^{-4}$")]
    for axis, (alpha, title) in zip(axes, panels):
        for key, colour, label, offset in [
            ("central template alone", BLUE, "Best-fit\ntemplate alone", (-6, 6)),
            ("3% bank", ORANGE, "Bank for a\n3% allowance", (6, -18)),
        ]:
            extra = np.array(
                [100 * (case["ratio_to_known_orbit"][alpha][key]["0.95"] - 1) for case in scales]
            )
            axis.plot(factor, extra, color=colour, marker="o", markersize=5)
            axis.annotate(
                label,
                (factor[-2], extra[-2]),
                xytext=offset,
                textcoords="offset points",
                ha="right" if offset[0] < 0 else "left",
                va="bottom" if offset[1] > 0 else "top",
                fontsize=11,
                color=TEXT,
            )
        where = crossing["3% bank"][alpha]["error_scale_factor"]
        axis.axvline(where, color=SECONDARY, lw=1.5, ls=(0, (6, 4)))
        axis.text(
            where + 0.06, 1.25, f"crossing ≈ {where:.1f}", fontsize=10, color=SECONDARY, va="bottom"
        )
        axis.set_yscale("log")
        axis.set_ylim(1, 300)
        axis.set_xlim(0.9, 4.1)
        axis.set_yticks([1, 3, 10, 30, 100, 300], ["1%", "3%", "10%", "30%", "100%", "300%"])
        axis.set_xticks([1, 2, 3, 4])
        axis.set_title(title, loc="left", fontsize=11, color=TEXT)
        axis.set_xlabel("Factor applied to the timing errors")
        axis.tick_params(which="minor", left=False)
    axes[0].set_ylabel("Extra amplitude needed for 95% detection")
    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.14, top=0.92, wspace=0.08)
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"wrote {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=FIGURES)
    parser.add_argument("figures", nargs="*", default=["sensitivity", "bank", "scaling", "j0437"])
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    style()
    known = {
        "sensitivity": (sensitivity, "sensitivity.png"),
        "j0437": (j0437_loss_curves, "j0437.png"),
        "bank": (j1400_bank, "placement.png"),
        "scaling": (j1400_scaled_errors, "scaling.png"),
    }
    for name in args.figures:
        if name not in known:
            sys.exit(f"unknown figure {name}; choose from {sorted(known)}")
        function, filename = known[name]
        function(args.out_dir / filename)


if __name__ == "__main__":
    main()
