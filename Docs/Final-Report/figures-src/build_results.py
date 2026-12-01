"""Every number, table body, and figure of Section 5 (Results).

Reads the per-image score files that the evaluation committed under
confhead/results/ and writes

  ../latex/tables/*.tex            table rows, \\input by the sections
  ../latex/figures/scene-scatter.pdf
  ../latex/figures/design-ablation.pdf
  results_numbers.md               every number quoted in the prose

Run from anywhere (needs numpy, pandas, matplotlib):

    python Docs/Final-Report/figures-src/build_results.py

Intervals are 95% percentile intervals of a bootstrap over scenes (2,000
resamples, seed 0), from confhead/src/evals/bootstrap.py. A difference between
two methods is paired: both are scored on the scenes of each resample.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
RESULTS = REPO / "confhead" / "results"
TABLES = HERE.parent / "latex" / "tables"
FIGURES = HERE.parent / "latex" / "figures"

sys.path.insert(0, str(REPO / "confhead" / "src"))
from evals.bootstrap import (  # noqa: E402
    N_BOOT,
    paired_scene_bootstrap_ci,
    scene_bootstrap_ci,
    scene_bootstrap_diff_ci,
)

FLIP = "flip_baseline_v2"
HEAD = "m1-features-only"  # the camera-only head
FULL = "run-v1-radar"  # the baseline of the run matrix, all 68 inputs
CONDITIONS = ["day", "rain", "night"]
GROUPS = ["all"] + CONDITIONS

# stage, run, what changes, channels, lowest dev loss (model_checkpoints.md), mark
RUNS = [
    (0, "run-v1-radar", "Nothing: the baseline", 68, "0.5589", ""),
    (0, "run-v1-radar-repeat", "Nothing: a repeat of the baseline", 68, "0.5581", ""),
    (0, "run-v0-no-radar", "No radar", 66, "0.5580", ""),
    (1, "m1-no-depth", "No depth channel", 67, "0.5607", ""),
    (1, "m1-no-temporal", "No temporal spread", 67, "0.5648", ""),
    (1, "m1-features-only", "Decoder features alone", 64, "0.5683", ""),
    (1, "m1-no-features", "No decoder features", 4, "0.6129", ""),
    (1, "m1-depth-only", "Depth channel alone", 1, "0.6368", ""),
    (1, "m1-temporal-only", "Temporal spread alone", 1, "0.6713", ""),
    (1, "m1-seed1", "Seed 1, which also picks other dev scenes", 68, "0.5622", r"$^{\dagger}$"),
    (2, "m2-radar-lidar-fit", "Radar residual from the lidar fit", 68, "0.5534", ""),
    (2, "m2-radius0", "Radar radius 0", 68, "0.5591", ""),
    (2, "m2-radius2", "Radar radius 2", 68, "0.5581", ""),
    (2, "m2-sweeps1", "The keyframe radar sweep only", 68, "0.5582", ""),
    (3, "m3-tau005", r"$\tau = 0.05$", 68, "0.4362", r"$^{\ast}$"),
    (3, "m3-tau02", r"$\tau = 0.2$", 68, "0.6349", r"$^{\ast}$"),
    (6, "m6-maxdepth50", r"Label depth range up to 50\,m", 68, "0.5633", r"$^{\ast}$"),
    (6, "m6-quarter-data", "38,000 train images per epoch, a quarter", 68, "0.5664", ""),
]
# Labels other than AbsRel > 0.10 within 1-80 m: AUROC, ECE, Brier not comparable.
OTHER_LABELS = {"m3-tau005", "m3-tau02", "m6-maxdepth50"}
# Other labeled cells and another clip of the depth: AUSE and AURG not comparable either.
OTHER_CELLS = {"m6-maxdepth50"}

notes: list[str] = []


def note(line: str = "") -> None:
    print(line)
    notes.append(line)


# ----------------------------------------------------------------------------
# Load and check
# ----------------------------------------------------------------------------
def load(name: str) -> pd.DataFrame:
    folder = RESULTS / name
    csvs = sorted(folder.glob("*.csv"))
    assert len(csvs) == 1, f"{folder}: expected one CSV, found {csvs}"
    return pd.read_csv(csvs[0]).sort_values("key").reset_index(drop=True)


names = [r[1] for r in RUNS] + [FLIP]
data = {n: load(n) for n in names}
ref = data[HEAD]

note("# Numbers behind Section 5")
note()
note(f"Written by `build_results.py`. Intervals: 95%, bootstrap over scenes, {N_BOOT} resamples.")
note()
note("## Checks (rubric gate 2)")
for n, df in data.items():
    if n in OTHER_CELLS:
        continue
    assert list(df["key"]) == list(ref["key"]), f"{n}: other images than {HEAD}"
    assert (df["condition"] == ref["condition"]).all() and (df["scene"] == ref["scene"]).all()
    assert (df["n_labeled"] == ref["n_labeled"]).all(), f"{n}: other labeled cells"
    # AUSE + AURG is the area between the random and the oracle curve. It does not
    # depend on the score, so it is equal for every method on the same cells.
    gap = np.abs((df["ause"] + df["aurg"]) - (ref["ause"] + ref["aurg"])).max()
    assert gap < 1e-4, f"{n}: oracle area differs from {HEAD} by {gap}"
note(f"- {len(data) - len(OTHER_CELLS)} score files share the same {len(ref):,} images, "
     "the same labeled cells per image, and the same oracle area per image.")
md50 = data["m6-maxdepth50"]
note(f"- m6-maxdepth50: {len(md50):,} images, {int(md50['n_labeled'].sum()):,} labeled cells "
     f"(the others: {int(ref['n_labeled'].sum()):,}), {int(md50['n_wrong'].sum()):,} wrong "
     f"(the others: {int(ref['n_wrong'].sum()):,}); oracle area {(md50['ause'] + md50['aurg']).mean():.4f} "
     f"(the others: {(ref['ause'] + ref['aurg']).mean():.4f}). Its error is measured on a depth clipped "
     "at 50 m, so its AUSE and AURG are not comparable.")

committed = pd.read_csv(RESULTS / "results_table.csv")
worst = 0.0
for _, row in committed.iterrows():
    if row["model"] not in data:
        continue
    sub = data[row["model"]]
    sub = sub[sub["condition"] == row["condition"]]
    for m in ["ause", "aurg", "auroc", "ece", "brier"]:
        mean, lo, hi = scene_bootstrap_ci(sub[m], sub["scene"])
        worst = max(worst, abs(mean - row[m]), abs(lo - row[f"{m}_lo"]), abs(hi - row[f"{m}_hi"]))
assert worst < 1e-9, f"does not reproduce results_table.csv (max gap {worst})"
note("- Reproduces every mean and interval of `confhead/results/results_table.csv`.")
note()


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def group(df: pd.DataFrame, g: str) -> pd.DataFrame:
    return df if g == "all" else df[df["condition"] == g]


def ci(name: str, metric: str, g: str = "all"):
    sub = group(data[name], g)
    return scene_bootstrap_ci(sub[metric], sub["scene"])


def paired(a: str, b: str, metric: str, g: str = "all"):
    """mean(a) - mean(b) on the same images, with its paired interval."""
    da, db = group(data[a], g), group(data[b], g)
    assert list(da["key"]) == list(db["key"])
    return paired_scene_bootstrap_ci(da[metric].to_numpy(), db[metric].to_numpy(), da["scene"].to_numpy())


def scene_ratio_ci(num: np.ndarray, den: np.ndarray, scenes: np.ndarray, seed: int = 0):
    """sum(num) / sum(den) with a scene-bootstrap interval."""
    _, inv = np.unique(scenes, return_inverse=True)
    k = inv.max() + 1
    sn = np.bincount(inv, weights=num, minlength=k)
    sd = np.bincount(inv, weights=den, minlength=k)
    drawn = np.random.default_rng(seed).integers(0, k, size=(N_BOOT, k))
    boot = sn[drawn].sum(axis=1) / sd[drawn].sum(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(sn.sum() / sd.sum()), float(lo), float(hi)


def recovered(name: str, g: str = "all"):
    """Share of the oracle's gain over a random order that the method reaches."""
    sub = group(data[name], g)
    return scene_ratio_ci(sub["aurg"].to_numpy(), (sub["aurg"] + sub["ause"]).to_numpy(), sub["scene"].to_numpy())


def cell(t, dec: int = 4) -> str:
    v, lo, hi = t
    return f"{v:.{dec}f}\\,{{\\scriptsize[{lo:.{dec}f},\\,{hi:.{dec}f}]}}"


def signed(t, scale: float = 1e4, dec: int = 1) -> str:
    v, lo, hi = (x * scale for x in t)
    return f"${v:+.{dec}f}$\\,{{\\scriptsize[${lo:+.{dec}f}$,\\,${hi:+.{dec}f}$]}}"


def txt(t, dec: int = 4) -> str:
    v, lo, hi = t
    return f"{v:.{dec}f} [{lo:.{dec}f}, {hi:.{dec}f}]"


def write(name: str, rows: list[str]) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    head = "% Written by figures-src/build_results.py. Do not edit by hand.\n"
    (TABLES / name).write_text(head + "\n".join(rows) + "\n")


# ----------------------------------------------------------------------------
# Evaluation set and label counts (Table: labelcounts)
# ----------------------------------------------------------------------------
note("## Evaluation set")
rows = []
for g in CONDITIONS + ["all"]:
    sub = group(ref, g)
    n_img, n_lab, n_wrong = len(sub), int(sub["n_labeled"].sum()), int(sub["n_wrong"].sum())
    n_sc = sub["scene"].nunique()
    note(f"- {g}: {n_sc} scenes, {n_img:,} images, {n_lab:,} labeled cells, "
         f"{n_lab / n_img:,.0f} per image, {100 * n_wrong / n_lab:.1f}% wrong")
    if g == "all":
        rows.append("\\midrule")
    rows.append(f"{g.capitalize():5s} & {n_sc} & {n_img:,} & {n_lab / n_img:,.0f} & {100 * n_wrong / n_lab:.1f}\\,\\% \\\\")
write("labelcounts.tex", rows)
nan_auroc = {n: int(data[n]["auroc"].isna().sum()) for n in (HEAD, FULL, FLIP)}
note(f"- images with one class only (no AUROC): {nan_auroc}")
note(f"- images with fewer than 2 labeled cells: {int((ref['n_labeled'] < 2).sum())}; "
     f"minimum labeled cells in an image: {int(ref['n_labeled'].min())}")
note()

# ----------------------------------------------------------------------------
# Main table: all validation images
# ----------------------------------------------------------------------------
oracle = {g: scene_bootstrap_ci((group(ref, g)["ause"] + group(ref, g)["aurg"]), group(ref, g)["scene"]) for g in GROUPS}

MAIN = [
    (FLIP, "Flip disagreement", "two passes", "no"),
    ("m1-depth-only", "", "depth channel", "no"),
    ("m1-temporal-only", "", "temporal spread", "yes"),
    (HEAD, "", "decoder features", "no"),
    ("m1-no-temporal", "", "all but temporal", "no"),
    (FULL, "", "all 68 channels", "yes"),
]
note("## Main comparison (all validation images)")
note(f"- oracle gain over random (AUSE + AURG): {txt(oracle['all'])}")
rows = [f"Random order & -- & no & {cell(oracle['all'])} & 0 & 0.5 & -- & -- \\\\", "\\midrule"]
for name, label, reads, lidar in MAIN:
    a, g_, r = ci(name, "ause"), ci(name, "aurg"), ci(name, "auroc", "all")
    rec = recovered(name)
    note(f"- {name}: AUSE {txt(a)}  AURG {txt(g_)}  AUROC {txt(r, 3)}  "
         f"ECE {ci(name, 'ece')[0]:.3f}  Brier {ci(name, 'brier')[0]:.3f}  "
         f"recovers {100 * rec[0]:.1f}% [{100 * rec[1]:.1f}, {100 * rec[2]:.1f}] of the oracle gain")
    cal = "-- & --" if name == FLIP else f"{ci(name, 'ece')[0]:.3f} & {ci(name, 'brier')[0]:.3f}"
    tt = "" if name == FLIP else f"\\texttt{{{name}}}"
    rows.append(f"{label}{tt} & {reads} & {lidar} & {cell(a)} & {cell(g_)} & {cell(r, 3)} & {cal} \\\\")
    if name in (FLIP, "m1-temporal-only"):
        rows.append("\\midrule")
rows += ["\\midrule", f"Oracle & true error & -- & 0 & {cell(oracle['all'])} & 1 & -- & -- \\\\"]
write("main.tex", rows)

note()
note("### Paired differences, all validation images")
for a, b in [(HEAD, FLIP), (FULL, FLIP), (FULL, HEAD), ("m1-no-temporal", HEAD), ("m1-depth-only", FLIP),
             ("m1-depth-only", HEAD), ("m1-temporal-only", HEAD), ("m1-temporal-only", "m1-depth-only")]:
    note(f"- {a} minus {b}: AUSE {txt(paired(a, b, 'ause'), 5)}  AURG {txt(paired(a, b, 'aurg'), 5)}  "
         f"AUROC {txt(paired(a, b, 'auroc'), 4)}")
for g in GROUPS:
    h, f = group(data[HEAD], g), group(data[FLIP], g)
    red = scene_ratio_ci((f["ause"] - h["ause"]).to_numpy(), f["ause"].to_numpy(), h["scene"].to_numpy())
    note(f"- AUSE reduction of {HEAD} against flip, {g}: {100 * red[0]:.1f}% [{100 * red[1]:.1f}, {100 * red[2]:.1f}]")
d, f, h = (ci(n, "ause")[0] for n in ("m1-depth-only", FLIP, HEAD))
note(f"- the depth-only head closes {100 * (f - d) / (f - h):.0f}% of the AUSE gap between flip and {HEAD}")
note()

# ----------------------------------------------------------------------------
# Conditions
# ----------------------------------------------------------------------------
note("## Conditions")
COND = [(FLIP, "Flip disagreement"), (HEAD, "Head, features only"), (FULL, "Head, all inputs")]
rows = []
for g in CONDITIONS:
    n_sc, n_img = group(ref, g)["scene"].nunique(), len(group(ref, g))
    note(f"### {g} ({n_sc} scenes, {n_img:,} images); oracle gain {txt(oracle[g])}")
    for i, (name, label) in enumerate(COND):
        a, g_, r = ci(name, "ause", g), ci(name, "aurg", g), ci(name, "auroc", g)
        rec = recovered(name, g)
        delta = "--" if name == FLIP else signed(paired(name, FLIP, "ause", g), 1.0, 4)
        note(f"- {name}: AUSE {txt(a)}  AURG {txt(g_)}  AUROC {txt(r, 3)}  ECE {txt(ci(name, 'ece', g), 3)}  "
             f"Brier {txt(ci(name, 'brier', g), 3)}  recovers {100 * rec[0]:.1f}% [{100 * rec[1]:.1f}, {100 * rec[2]:.1f}]"
             + ("" if name == FLIP else f"  AUSE minus flip {txt(paired(name, FLIP, 'ause', g), 4)}"))
        first = f"{g.capitalize()} ({n_sc})" if i == 0 else ""
        rows.append(f"{first} & {label} & {cell(a)} & {delta} & {cell(g_)} & {cell(r, 3)} \\\\")
    note(f"- {FULL} minus {HEAD}: AUSE {txt(paired(FULL, HEAD, 'ause', g), 5)}  AUROC {txt(paired(FULL, HEAD, 'auroc', g), 4)}")
    if g != "night":
        rows.append("\\midrule")
write("conditions.tex", rows)

note("### Between conditions (other scenes, so unpaired)")
for name in (HEAD, FLIP):
    for a, b in [("night", "day"), ("rain", "day"), ("night", "rain")]:
        da, db = group(data[name], a), group(data[name], b)
        for m, dec in [("ause", 4), ("auroc", 3), ("ece", 3)]:
            if name == FLIP and m == "ece":
                continue
            note(f"- {name}, {a} minus {b}, {m}: {txt(scene_bootstrap_diff_ci(da[m], da['scene'], db[m], db['scene']), dec)}")
note()

# ----------------------------------------------------------------------------
# Input ablation and design ablation: paired difference from the baseline
# ----------------------------------------------------------------------------
note("## Ablations: AUSE minus the baseline run-v1-radar, all validation images (units of 1e-4)")
delta = {}
for _, name, *_ in RUNS:
    if name == FULL or name in OTHER_CELLS:
        continue
    delta[name] = paired(name, FULL, "ause")
    v, lo, hi = (1e4 * x for x in delta[name])
    extra = ""
    if name not in OTHER_LABELS:
        extra = f"   AUROC diff {txt(paired(name, FULL, 'auroc'), 4)}"
    note(f"- {name}: AUSE {ci(name, 'ause')[0]:.4f}  delta {v:+.1f} [{lo:+.1f}, {hi:+.1f}]{extra}")
note("- per condition, the runs whose interval excludes zero over all images:")
for name, t in delta.items():
    if t[1] > 0 or t[2] < 0:
        per = "  ".join(f"{g} {1e4 * paired(name, FULL, 'ause', g)[0]:+.1f} "
                        f"[{1e4 * paired(name, FULL, 'ause', g)[1]:+.1f}, {1e4 * paired(name, FULL, 'ause', g)[2]:+.1f}]"
                        for g in CONDITIONS)
        note(f"  - {name}: {per}")
note()

B, N = "$\\bullet$", "--"
INPUT = [  # run, features, depth, temporal, radar
    (FULL, B, B, B, B), ("run-v1-radar-repeat", B, B, B, B), ("run-v0-no-radar", B, B, B, N),
    ("m1-no-depth", B, N, B, B), ("m1-no-temporal", B, B, N, B), (HEAD, B, N, N, N),
    ("m1-no-features", N, B, B, B), ("m1-depth-only", N, B, N, N), ("m1-temporal-only", N, N, B, N),
]
rows = []
for name, *marks in INPUT:
    d = "0" if name == FULL else signed(delta[name])
    rows.append(f"\\texttt{{{name}}} & {' & '.join(marks)} & {ci(name, 'ause')[0]:.4f} & {d} \\\\")
    if name in ("run-v1-radar-repeat", HEAD):
        rows.append("\\midrule")
write("input-ablation.tex", rows)

rows, last = [], 0
for stage, name, what, ch, dev, mark in RUNS:
    if stage != last:
        rows.append("\\midrule")
        last = stage
    star = "$^{\\ddagger}$" if name in OTHER_CELLS else ""
    rows.append(f"{stage} & \\texttt{{{name}}} & {what} & {ch} & {dev}{mark} & "
                f"{ci(name, 'ause')[0]:.4f}{star} & {ci(name, 'aurg')[0]:.4f}{star} & "
                f"{ci(name, 'auroc')[0]:.3f}{'$^{\\ast}$' if name in OTHER_LABELS else ''} \\\\")
write("runs.tex", rows)

# ----------------------------------------------------------------------------
# Calibration
# ----------------------------------------------------------------------------
note("## Calibration (raw probabilities, no correction for the class weight)")
for name in (HEAD, "m1-no-temporal", FULL):
    note(f"- {name}: " + "  ".join(f"{g} ECE {txt(ci(name, 'ece', g), 3)} Brier {txt(ci(name, 'brier', g), 3)}" for g in GROUPS))
for g in GROUPS:
    sub = group(ref, g)
    p = sub["n_wrong"].sum() / sub["n_labeled"].sum()
    note(f"- {g}: share of wrong cells {p:.3f}; Brier of a constant prediction at that share {p * (1 - p):.3f}")
note()

# ----------------------------------------------------------------------------
# Where the head loses to flip disagreement
# ----------------------------------------------------------------------------
note("## Failures: images and scenes where flip has the lower AUSE than the camera-only head")
h, f = data[HEAD], data[FLIP]
lose = h["ause"].to_numpy() > f["ause"].to_numpy()
for g in GROUPS:
    m = np.ones(len(h), bool) if g == "all" else (h["condition"] == g).to_numpy()
    note(f"- {g}: {100 * lose[m].mean():.1f}% of images ({int(lose[m].sum()):,} of {int(m.sum()):,})")
for cam in sorted(h["camera"].unique()):
    m = (h["camera"] == cam).to_numpy()
    note(f"- {cam}: {100 * lose[m].mean():.1f}% of images; AUSE head {h['ause'][m].mean():.4f}, flip {f['ause'][m].mean():.4f}; "
         f"AUROC head {h['auroc'][m].mean():.3f}")
lost = h[lose]
frac_wrong = lost["n_wrong"].sum() / lost["n_labeled"].sum()
note(f"- in the lost images: {frac_wrong:.3f} of labeled cells wrong, {lost['n_labeled'].mean():,.0f} labels per image, "
     f"oracle gain {(lost['ause'] + lost['aurg']).mean():.4f} (all images: {(h['ause'] + h['aurg']).mean():.4f})")
per_scene = pd.DataFrame({
    "condition": h.groupby("scene")["condition"].first(),
    "head": h.groupby("scene")["ause"].mean(),
    "flip": f.groupby("scene")["ause"].mean(),
    "full": data[FULL].groupby("scene")["ause"].mean(),
})
note(f"- scenes where flip has the lower mean AUSE: {int((per_scene['head'] > per_scene['flip']).sum())} of {len(per_scene)}")
worst = per_scene.assign(ratio=per_scene["head"] / per_scene["flip"]).sort_values("ratio", ascending=False).head(5)
for s, r in worst.iterrows():
    note(f"  - {s} ({r['condition']}): head {r['head']:.4f}, flip {r['flip']:.4f}")
for g in CONDITIONS:
    ps = per_scene[per_scene["condition"] == g]
    note(f"- {g}: per-scene AUSE of the head from {ps['head'].min():.4f} to {ps['head'].max():.4f}, "
         f"of flip from {ps['flip'].min():.4f} to {ps['flip'].max():.4f}")
note()

# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
STYLE = {"day": ("#2a78d6", "o"), "rain": ("#eb6834", "s"), "night": ("#1baf7a", "^")}
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.linewidth": 0.6, "pdf.fonttype": 42, "mathtext.fontset": "stix",
})

# Figure: per-scene AUSE, flip against the camera-only head.
fig, ax = plt.subplots(figsize=(3.2, 3.0))
hi = 1.05 * max(per_scene["flip"].max(), per_scene["head"].max())
ax.plot([0, hi], [0, hi], color=MUTED, lw=0.7, ls=(0, (4, 3)), zorder=1)
ax.text(0.60 * hi, 0.63 * hi, "equal AUSE", rotation=45, color=MUTED, fontsize=7, ha="center", va="bottom",
        rotation_mode="anchor")
for g in CONDITIONS:
    ps = per_scene[per_scene["condition"] == g]
    color, marker = STYLE[g]
    ax.scatter(ps["flip"], ps["head"], s=16, marker=marker, color=color, edgecolor="white", linewidth=0.4,
               label=f"{g.capitalize()} ({len(ps)} scenes)", zorder=3)
ax.set_xlim(0, hi)
ax.set_ylim(0, hi)
ax.set_aspect("equal")
ax.set_xlabel("AUSE of flip disagreement, per scene")
ax.set_ylabel("AUSE of the camera-only head, per scene")
ax.grid(color=GRID, lw=0.5)
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.legend(loc="upper left", frameon=False, handletextpad=0.2, borderaxespad=0.2)
fig.tight_layout(pad=0.3)
FIGURES.mkdir(parents=True, exist_ok=True)
fig.savefig(FIGURES / "scene-scatter.pdf")
plt.close(fig)

# Figure: design ablations, paired AUSE difference from the baseline.
DESIGN = [
    ("Training noise", [("run-v1-radar-repeat", "Repeat of the baseline"), ("m1-seed1", "Seed 1")]),
    ("Radar", [("run-v0-no-radar", "No radar"), ("m2-radius0", "Radius 0"), ("m2-radius2", "Radius 2"),
               ("m2-sweeps1", "Keyframe sweep only"), ("m2-radar-lidar-fit", "Residual from lidar fit")]),
    ("Labels and data", [("m3-tau005", r"$\tau = 0.05$"), ("m3-tau02", r"$\tau = 0.2$"),
                         ("m6-quarter-data", "A quarter of the data")]),
]
fig, ax = plt.subplots(figsize=(3.2, 2.7))
y, ticks, labels = 0.0, [], []
band = [1e4 * x for x in delta["run-v1-radar-repeat"][1:]]
ax.axvspan(band[0], band[1], color="#f0efec", zorder=0)
ax.axvline(0, color=MUTED, lw=0.7, zorder=1)
for title, runs in DESIGN:
    ax.text(-0.02, y, title, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7,
            color=INK, fontweight="bold")
    y -= 1
    for name, label in runs:
        v, lo, hi_ = (1e4 * x for x in delta[name])
        ax.plot([lo, hi_], [y, y], color="#2a78d6", lw=1.4, solid_capstyle="round", zorder=2)
        ax.plot([v], [y], marker="o", ms=4, color="#2a78d6", mec="white", mew=0.5, zorder=3)
        ticks.append(y)
        labels.append(label)
        y -= 1
    y -= 0.3
ax.set_yticks(ticks)
ax.set_yticklabels(labels)
ax.tick_params(axis="y", length=0)
ax.set_ylim(y + 0.6, 0.7)
ax.set_xlabel(r"AUSE minus the baseline ($\times 10^{-4}$)", loc="right")
ax.grid(axis="x", color=GRID, lw=0.5)
ax.set_axisbelow(True)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
fig.tight_layout(pad=0.3)
fig.savefig(FIGURES / "design-ablation.pdf")
plt.close(fig)

(HERE / "results_numbers.md").write_text("\n".join(notes) + "\n")
print(f"\nWrote tables to {TABLES}, figures to {FIGURES}, and results_numbers.md")
