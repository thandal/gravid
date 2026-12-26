"""Generate manuscript figures from the verified measurements."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import O4, rows

BLUE = "#155583"
TEAL = "#00796E"
RED = "#BD491A"
INK = "#26374A"


def panel(ax, title, direction="y"):
    ax.set_title(title, loc="left", fontsize=11, weight="bold", color=INK, pad=10)
    ax.grid(axis=direction, color="#DFE5EB", linewidth=.7)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=6)
    for edge in ax.spines.values():
        edge.set_visible(False)


def sensitivity(result):
    tile = [t for t in result["first"]["tiles"] if t["n"]]
    mid = np.array([(r["low"]+r["high"])/2 for r in tile])
    h = np.array([r["h95"] for r in tile])*1e25
    limits = np.array([r["interval"] for r in tile]).T*1e25
    alt = np.array([r["binning"] for r in tile]).T*1e25
    fig, (a, b) = plt.subplots(2, 1, figsize=(8.1, 4.7), sharex=True, layout="constrained")
    panel(a, "A   Loudest unmarked peak per tile")
    panel(b, "B   Strain for 95% first-stage recovery")
    for ax in (a, b):
        ax.axvspan(449.36, 500, color="#EBEFF2")
        ax.set_yscale("log")
        ax.minorticks_off()
        ax.set_xlim(50, 500)
        ax.text(475, .48, "No reference", rotation=90, transform=ax.get_xaxis_transform(),
                ha="center", va="center", color="#455B72", size=9)
    z = [r["z"] for r in tile]
    a.vlines(mid, 4, z, color="#ACBFCC", lw=2)
    a.scatter(mid, z, c=[RED if i == 7 else BLUE for i in range(len(tile))], s=34)
    a.set(ylim=(4, 90), ylabel="Robust score")
    a.set_yticks([5, 10, 20, 40, 80], ["5", "10", "20", "40", "80"])
    a.text(mid[7]+10, z[7], "272.013 Hz", va="center", color=RED, fontsize=9)
    a.annotate("Rank threshold unreachable", (mid[8], z[8]), xytext=(316, 24),
               arrowprops=dict(arrowstyle="->", color=INK), fontsize=9, color=INK)
    b.vlines(mid, alt.min(axis=0), alt.max(axis=0), color="#C7D5E0", lw=9,
             label="Range across bin counts")
    b.vlines(mid, *limits, color=BLUE, lw=2, label="90% bootstrap interval")
    b.scatter(mid, h, color=BLUE, s=24, label="Ten-bin fit", zorder=3)
    b.set(xlabel="Gravitational-wave frequency (Hz)", ylabel=r"Strain ($10^{-25}$)",
          ylim=(.48, 8), xticks=np.arange(50, 501, 50))
    b.set_yticks([.6, 1, 2, 4, 7], ["0.6", "1", "2", "4", "7"])
    b.legend(loc="upper right", bbox_to_anchor=(.89, 1.04), fontsize=8.5, frameon=False)
    return fig


def recurrence(result):
    cases = [s for s in result["o4c"]["subjects"] if s["groups"]]
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.1, 3.8), sharey=True, layout="constrained")
    panel(a, "A   O4c recurrence", "x")
    panel(b, "B   Recovery at reduced amplitudes", "x")
    y = np.arange(len(cases))
    for ax in (a, b):
        ax.axhspan(3.5, 8.5, color="#F1F5F7", zorder=-1)
        ax.set_ylim(len(y)-.5, -1.5)
    a.set_yticks(y, [s["id"]+"    "+format(s["hz"], ".3f")+" Hz" for s in cases])
    a.set(xscale="log", xlim=(.003, 1.05), xlabel="Joint rank fraction")
    a.set_xticks([.005, .02, .1, .5, 1], ["0.005", "0.02", "0.1", "0.5", "1"])
    a.minorticks_off()
    a.axvline(.005, color=RED, linestyle="--")
    a.text(.006, -.8, "Threshold", color=RED, size=9)
    a.scatter([s["ranks"]["joint"] for s in cases], y, color=BLUE, s=30)
    b.set(xlim=(0, 95), xlabel="Injected signals recovered (%)")
    b.axvline(80, color=RED, linestyle="--")
    b.text(78, -.8, "Required lower bound", ha="right", color=RED, size=9)
    for j, (model, label, mark, color) in enumerate(
            [("2024", "2024", "o", BLUE), ("2026", "2026", "s", TEAL),
             ("dr4", "DR4", "^", "#855A9F")]):
        values = [s["groups"][model] for s in cases]
        b.scatter([100*r["recovered"]/r["n"] for r in values], y+.23*(j-1), label=label,
                  marker=mark, color=color, s=23)
    b.legend(loc="lower center", frameon=False, fontsize=9)
    return fig


def tracks(result):
    case = next(c for c in result["phase"]["candidates"] if c["cell"] == 28358)
    table = [r for r in rows(O4 / "tracks.csv") if r["cell"] == "28358"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.1, 3.2), layout="constrained",
                               gridspec_kw={"width_ratios": [1.32, 1]})
    panel(a, "A   Two histories near 333.58 Hz")
    panel(b, "B   Coherence along the track")
    days = [float(r["days"]) for r in table]
    for field, label, color in (("track_hz", "Power track", BLUE),
                                ("smooth_hz_in_track_frame", "Smooth fit", RED)):
        a.scatter(days, [(float(r[field])-float(r["endpoint_hz"]))*1e6 for r in table],
                  s=6, color=color, label=label)
    a.set(xlabel="Days from first interval start", ylabel="Offset from track endpoint (µHz)")
    a.legend(frameon=False, fontsize=9, markerscale=2)
    points = case["trend"]["points"]
    z = np.array([r["phase_z"] for r in points])
    labels = [str(int(r["days"])) for r in points]
    b.axhline(0, color=INK, lw=.8)
    b.plot(labels, z, "o-", color=TEAL, lw=1.5)
    b.scatter([labels[z.argmax()]], [z.max()], color=RED, s=35, zorder=3)
    b.set(xlabel="Coherent span (days)", ylabel="Standardized excess")
    b.tick_params(axis="x", labelsize=8, labelrotation=45)
    return fig


def figures(result, directory):
    directory.mkdir(exist_ok=True, parents=True)
    with plt.rc_context({"font.size": 10, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK}):
        for plot in (sensitivity, recurrence, tracks):
            fig = plot(result)
            fig.savefig(directory / (plot.__name__ + ".png"), dpi=200)
            plt.close(fig)
