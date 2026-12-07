"""Train and dev loss per epoch of the 18 heads (Figure fig:losscurve, Appendix B).

The data is the history.json of each run folder in csci566-depthconf/confhead on
Hugging Face, the runs trained on the complete cache on 2026-11-17. Copies are in
histories/, one file per run. To refresh them (the repository is gated, so log in
with `hf auth login` first), from this folder:

    hf download csci566-depthconf/confhead --include "*/history.json" --local-dir /tmp/confhead-runs
    for d in /tmp/confhead-runs/*/; do cp "$d/history.json" "histories/$(basename "$d").json"; done
    rm histories/trial-run-v1-radar.json    # a one-epoch trial, not one of the 18 runs

Then redraw (needs matplotlib):

    python Docs/Final-Report/figures-src/plot_losscurve.py

Output: ../latex/figures/losscurve.pdf
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
HISTORIES = HERE / "histories"
OUT = HERE.parent / "latex" / "figures" / "losscurve.pdf"

BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
MAGENTA, GREEN, VIOLET, RED = "#e87ba4", "#008300", "#6250d6", "#e34948"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"

# The 15 runs that share the labels of the baseline (tau = 0.10, depth up to 80 m):
# (run, legend label or None to share the entry above, color, line style).
# The color names the input set. The six runs that read all 68 channels on the
# same dev scenes share one legend entry; their curves coincide at this scale.
SAME_LABELS = [
    ("run-v1-radar", "all inputs: baseline, its repeat, four radar settings", BLUE, "-"),
    ("run-v1-radar-repeat", None, BLUE, "-"),
    ("m2-radar-lidar-fit", None, BLUE, "-"),
    ("m2-radius0", None, BLUE, "-"),
    ("m2-radius2", None, BLUE, "-"),
    ("m2-sweeps1", None, BLUE, "-"),
    ("m1-seed1", "all inputs, seed 1 (other dev scenes)", BLUE, ":"),
    ("m6-quarter-data", "all inputs, a quarter of the images per epoch", BLUE, "--"),
    ("run-v0-no-radar", "no radar", ORANGE, "-"),
    ("m1-no-depth", "no depth channel", AQUA, "-"),
    ("m1-no-temporal", "no temporal spread", YELLOW, "-"),
    ("m1-features-only", "decoder features only", MAGENTA, "-"),
    ("m1-no-features", "no decoder features", GREEN, "-"),
    ("m1-depth-only", "depth channel only", VIOLET, "-"),
    ("m1-temporal-only", "temporal spread only", RED, "-"),
]

# The three runs trained on other labels, whose loss is on another scale, with
# the baseline for reference: (run, label written at the line end, color, style).
OTHER_LABELS = [
    ("m3-tau02", r"$\tau = 0.2$", MUTED, "-"),
    ("m6-maxdepth50", "labels up to 50 m", MUTED, "--"),
    ("run-v1-radar", "baseline", BLUE, "-"),
    ("m3-tau005", r"$\tau = 0.05$", MUTED, "-"),
]


def load(run: str) -> list[dict]:
    return json.loads((HISTORIES / f"{run}.json").read_text())


def style(ax, title: str) -> None:
    ax.set_title(title, fontsize=8.5, color=INK, loc="left", pad=4)
    ax.set_xlabel("Epoch", fontsize=8, color=MUTED)
    ax.set_xticks(range(1, 9))
    ax.tick_params(labelsize=7.5, colors=MUTED, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def main() -> None:
    runs = {path.stem for path in HISTORIES.glob("*.json")}
    drawn = {run for run, *_ in SAME_LABELS} | {run for run, *_ in OTHER_LABELS}
    assert runs == drawn and len(runs) == 18, sorted(runs ^ drawn)

    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                         "pdf.fonttype": 42})
    fig, (ax_train, ax_dev, ax_other) = plt.subplots(
        1, 3, figsize=(6.5, 3.05), gridspec_kw={"width_ratios": [1, 1, 1.05]})

    for run, _, color, dash in SAME_LABELS:
        history = load(run)
        assert [row["epoch"] for row in history] == list(range(1, 9)), run
        epochs = [row["epoch"] for row in history]
        kwargs = dict(color=color, linestyle=dash, linewidth=1.3, solid_capstyle="round")
        ax_train.plot(epochs, [row["train_loss"] for row in history], **kwargs)
        ax_dev.plot(epochs, [row["dev_loss"] for row in history], **kwargs)

    ends = []
    for run, label, color, dash in OTHER_LABELS:
        history = load(run)
        dev = [row["dev_loss"] for row in history]
        ax_other.plot(range(1, 9), dev, color=color, linestyle=dash, linewidth=1.3, solid_capstyle="round")
        ends.append((dev[-1], f"{label}  {min(dev):.4f}"))

    # Direct labels at the line ends, with the lowest dev loss of the run, pushed
    # apart so that the baseline and the 50 m run do not overlap.
    gap, y_last = 0.016, None
    for value, text in sorted(ends):
        y = value if y_last is None else max(value, y_last + gap)
        ax_other.annotate(text, xy=(8, value), xytext=(8.3, y), fontsize=6.5, color=INK, va="center",
                          arrowprops=dict(arrowstyle="-", color=GRID, linewidth=0.5))
        y_last = y

    style(ax_train, "(a) Train loss")
    style(ax_dev, "(b) Dev loss")
    style(ax_other, "(c) Dev loss, runs with other labels")
    ax_train.set_ylabel("Class-weighted BCE on labeled cells", fontsize=8, color=MUTED)
    low = min(ax.get_ylim()[0] for ax in (ax_train, ax_dev))
    high = max(ax.get_ylim()[1] for ax in (ax_train, ax_dev))
    for ax in (ax_train, ax_dev):
        ax.set_ylim(low, high)
    ax_other.set_xlim(1, 12.4)

    entries = [(label, color, dash) for _, label, color, dash in SAME_LABELS if label]
    handles = [Line2D([0], [0], color=color, linestyle=dash, linewidth=1.5) for _, color, dash in entries]
    fig.legend(handles, [label for label, _, _ in entries], loc="lower center", ncol=3, fontsize=7,
               frameon=False, handlelength=2.4, columnspacing=1.4, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.2, 1, 1), w_pad=1.2)
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
