"""Draw the README figures from reports/. Run:  python -m scripts.figures"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.within_paper import CONDITIONS, controlled_pairs, same
from zif8ml.data import ROOT, load_clean
from zif8ml.model import FACET_MODEL, FEATURES, SIZE_MODEL, Predictor, facet_table, size_table

OUT = ROOT / "reports" / "figures"
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
SOLVENT_COLOR = {"Methanol": BLUE, "Water": ORANGE, "Other": AQUA}
LABELS = {
    "ligand_zn_ratio": "HmIm/Zn ratio", "zn_conc_mM": "Zn concentration",
    "time_min": "Reaction time", "modulator_zn_ratio": "Modulator dose",
    "temperature_C": "Temperature", "stirring": "Stirring", "zinc_salt": "Zinc salt",
    "solvent_class": "Solvent", "modulator": "Modulator type",
}
plt.rcParams.update({
    "font.family": ["Segoe UI", "Arial", "DejaVu Sans"], "font.size": 10,
    "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": AXIS, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "xtick.major.size": 0, "ytick.major.size": 0, "axes.titlesize": 11,
    "axes.titlelocation": "left", "axes.titleweight": "bold", "legend.frameon": False,
    "savefig.dpi": 180, "savefig.bbox": "tight",
})


def nm(v, _=None):
    return f"{v:,.0f} nm" if v < 1000 else f"{v / 1000:,.0f} µm"


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name)
    plt.close(fig)


def parity(metrics):
    df = pd.read_csv(ROOT / "reports" / "oof_size.csv")
    s = metrics["scores"]["size"][SIZE_MODEL]["grouped"]
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    lim = np.array([8, 5e5])
    ax.fill_between(lim, lim / 2, lim * 2, color=MUTED, alpha=0.10, lw=0)
    ax.plot(lim, lim, color=MUTED, lw=1.5, ls=(0, (4, 2.7)))
    for name, color in SOLVENT_COLOR.items():
        g = df[df["solvent_class"] == name]
        ax.scatter(10 ** g["log_size"], 10 ** g["pred_log_size"], s=42, color=color,
                   edgecolor="white", lw=0.9, label=f"{name} (n={len(g)})", zorder=3)
    ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, aspect="equal",
           xlabel="Reported particle size (SEM/TEM)", ylabel="Predicted particle size")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(nm)
        axis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_title(f"Particle size, papers never seen in training\n"
                 f"R² = {s['r2'][0]:.2f} (log scale), {s['within_2x'][0]:.0%} within a factor of 2")
    ax.legend(loc="upper left", handletextpad=0.2)
    ax.text(2.2e4, 1.2e4, "shaded: within 2×", color=MUTED, fontsize=8.5, ha="left", va="top")
    ax.tick_params(pad=6)
    save(fig, "size_parity.png")


def leakage(metrics):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.1), gridspec_kw={"wspace": 0.5})
    panels = [("size", "r2", "Particle size: R²", (-0.15, 0.8)),
              ("facet", "roc_auc", "Well-faceted or not: ROC AUC", (0.45, 0.9))]
    for ax, (task, key, title, xlim) in zip(axes, panels):
        rows = sorted(metrics["scores"][task].items(), key=lambda kv: kv[1]["grouped"][key][0])
        for i, (name, v) in enumerate(rows):
            g, r = v["grouped"][key][0], v["random"][key][0]
            ax.plot([g, r], [i, i], color=AXIS, lw=2, zorder=2)
            ax.scatter(r, i, s=64, color=ORANGE, edgecolor="white", lw=1.5, zorder=3,
                       label="Random split (optimistic)" if i == 0 else None)
            ax.scatter(g, i, s=64, color=BLUE, edgecolor="white", lw=1.5, zorder=4,
                       label="Split by paper (honest)" if i == 0 else None)
        ax.set_yticks(range(len(rows)), [n for n, _ in rows])
        ax.set(xlim=xlim, ylim=(-0.6, len(rows) - 0.4), title=title)
        ax.grid(axis="y", visible=False)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h[::-1], lab[::-1], loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.12))
    save(fig, "validation_comparison.png")


def importance(metrics):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw={"wspace": 0.45})
    panels = [("size", "Particle size", "Increase in error when shuffled (log10 units)"),
              ("facet", "Well-faceted or not", "Drop in ROC AUC when shuffled")]
    for ax, (task, title, xlabel) in zip(axes, panels):
        rows = sorted(metrics["permutation_importance"][task].items(), key=lambda kv: kv[1][0])
        ax.barh([LABELS[k] for k, _ in rows], [v[0] for _, v in rows], height=0.55, color=BLUE,
                xerr=[v[1] for _, v in rows], error_kw={"ecolor": MUTED, "elinewidth": 1})
        ax.axvline(0, color=AXIS, lw=1)
        ax.set(title=title, xlabel=xlabel)
        ax.grid(axis="y", visible=False)
    save(fig, "feature_importance.png")


def response(df, model):
    """Average model response to HmIm/Zn within each main solvent, over the raw data."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"wspace": 0.3})
    rng = np.random.default_rng(0)
    for solvent in ("Methanol", "Water"):
        color = SOLVENT_COLOR[solvent]
        size = size_table(df).query("solvent_class == @solvent")
        facet = facet_table(df).query("solvent_class == @solvent")
        axes[0].scatter(size["ligand_zn_ratio"], size["size_nm"], s=26, color=color,
                        alpha=0.35, lw=0)
        axes[1].scatter(facet["ligand_zn_ratio"],
                        facet["faceted"] * 1.10 - 0.05 + rng.uniform(-0.03, 0.03, len(facet)),
                        s=26, color=color, alpha=0.35, lw=0)
        for ax, data, col in ((axes[0], size, "log_size"), (axes[1], facet, "p_faceted")):
            grid = np.geomspace(*data["ligand_zn_ratio"].quantile([0.05, 0.95]), 30)
            curve = np.array([model.predict(
                data[FEATURES].assign(ligand_zn_ratio=g))[col].mean() for g in grid])
            ax.plot(grid, 10 ** curve if col == "log_size" else curve, color=color, lw=2,
                    label=solvent, solid_capstyle="round")
    for ax in axes:
        ax.set(xscale="log", xlabel="HmIm/Zn molar ratio")
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:g}")
        ax.tick_params(which="both", length=0)
        ax.legend(loc="upper right" if ax is axes[0] else "center left")
    axes[0].set(yscale="log", title="Model: size falls with ligand in methanol, not water", ylabel="Particle size")
    axes[0].yaxis.set_major_formatter(nm)
    axes[0].yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    axes[1].set(title="Model: more ligand, fewer well-faceted crystals", ylabel="P(well-faceted)",
                ylim=(-0.12, 1.12), yticks=[0, 0.25, 0.5, 0.75, 1])
    save(fig, "ligand_ratio_response.png")


def within_paper(df):
    """Series from single papers in which only the ligand amount changed."""
    sized = size_table(df)
    trend = {}
    for doi, _, sign in controlled_pairs(df, "ligand_zn_ratio"):
        trend[doi] = trend.get(doi, 0) + sign
    fixed = [c for c in CONDITIONS if c != "ligand_zn_ratio"]
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    for doi in trend:
        left = [row for _, row in sized[sized["doi"] == doi].iterrows()]
        while left:
            head = left[0]
            series = [r for r in left if all(same(head[c], r[c]) for c in fixed)]
            left = [r for r in left if not all(same(head[c], r[c]) for c in fixed)]
            pts = pd.DataFrame(series).groupby("ligand_zn_ratio")["log_size"].mean()
            if len(pts) > 1:
                color = SOLVENT_COLOR[head["solvent_class"]]
                ax.plot(pts.index, 10 ** pts, color=color, lw=2, marker="o", ms=7, mec="white",
                        mew=1.2, label=head["solvent_class"])
    handles = dict(zip(*ax.get_legend_handles_labels()[::-1]))
    ax.legend(handles.values(), handles.keys(), loc="upper right")
    down = sum(t < 0 for t in trend.values())
    ax.set(xscale="log", yscale="log", xlabel="HmIm/Zn molar ratio", ylabel="Particle size",
           title=f"Only the ligand amount changed:\nparticles shrink in {down} of {len(trend)} papers")
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:g}")
    ax.yaxis.set_major_formatter(nm)
    ax.tick_params(which="both", length=0)
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    save(fig, "within_paper_ligand.png")


if __name__ == "__main__":
    m = json.loads((ROOT / "reports" / "metrics.json").read_text(encoding="utf-8"))
    assert m["final_models"] == {"size": SIZE_MODEL, "facet": FACET_MODEL}
    data = load_clean()
    parity(m)
    leakage(m)
    importance(m)
    response(data, Predictor(data))
    within_paper(data)
