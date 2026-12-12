"""Static figures for the README. Palette: fixed categorical order, one sequential hue."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, PowerNorm  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cfe3fa", "#7fb3f0", "#257de0", "#0b3f80"])

plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False,
                     "axes.spines.right": False, "font.family": "DejaVu Sans"})

TASK_LABELS = {
    "recall_mechanism": "Recall / mechanism", "diagnosis": "Diagnosis", "investigation": "Investigation / findings",
    "management": "Management", "adverse_effects": "Adverse effects", "prognosis_risk": "Prognosis / risk",
    "prevention": "Prevention / screening", "ethics_communication": "Ethics / communication",
    "evidence_appraisal": "Evidence appraisal",
    "unclassified": "Unclassified",
}
TASK_LABELS["clinical_judgment"] = "Clinical judgment (restraint,\nescalation, uncertainty)"


def _heat(ax, M, rows, cols, fmt="{:.0%}", vmax=None, gamma=1.0):
    ax.imshow(M, cmap=BLUES, aspect="auto", norm=PowerNorm(gamma, vmin=0, vmax=vmax or M.max()))
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(rows)), rows)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    vmax = vmax or M.max()
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if fmt and v > 0:
                ax.text(j, i, fmt.format(v) if v >= 0.005 else "<1%", ha="center", va="center", fontsize=8,
                        color="#ffffff" if v > 0.55 * vmax else TEXT)


def make_figures(shares, profiles, S, cells, MC, ALL, NAMES, OUT):
    t = shares["task"]
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    _heat(ax, t.values, [TASK_LABELS[i] for i in t.index], [NAMES[b].replace(" (", "\n(") for b in ALL])
    ax.set_title("What the clinician is asked to do (share of items, Ruler A)", loc="left", color=TEXT, fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{OUT}/figures/task_footprint.png", dpi=180)
    plt.close(fig)

    from cartography.blueprint import SYSTEMS, TASKS
    tasks = [x for x in TASKS if x not in ("unclassified", "evidence_appraisal")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 6.2), sharey=True)
    vmax = max(profiles[("system_x_task", b)].max() for b in MC)
    for ax, b in zip(axes, MC):
        p = profiles[("system_x_task", b)].reshape(len(SYSTEMS), len(TASKS))
        p = p[:, [TASKS.index(x) for x in tasks]]
        _heat(ax, p, [s.replace("_", " ") for s in SYSTEMS], [TASK_LABELS[x].split("\n")[0].split(" (")[0] for x in tasks],
              fmt=None, vmax=vmax, gamma=0.4)
        ax.tick_params(axis="x", rotation=60)
        for lab in ax.get_xticklabels():
            lab.set_ha("right")
        ax.set_title(NAMES[b], loc="left", color=TEXT, fontsize=11)
    fig.suptitle("Coverage maps: organ system x clinical task (share of items, square-root-like colour scale so small cells stay visible; white = none)",
                 x=0.01, ha="left", color=TEXT, fontsize=12)
    fig.tight_layout()
    fig.savefig(f"{OUT}/figures/system_x_task_maps.png", dpi=160)
    plt.close(fig)

    r = S["H4"]["results"]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    x = np.arange(len(MC))
    w = 0.26
    series = [("Chance", [r[b]["chance"] for b in MC]),
              ("Association solver (no reasoning)", [r[b]["association_acc"] for b in MC]),
              ("Longest option", [r[b]["longest_option_acc"] for b in MC])]
    for k, (name, vals) in enumerate(series):
        bars = ax.bar(x + (k - 1) * w, vals, w - 0.03, color=SERIES[k], label=name)
        if k == 1:
            for bx, v in zip(bars, vals):
                ax.text(bx.get_x() + bx.get_width() / 2, v + 0.01, f"{v:.0%}", ha="center", fontsize=9, color=TEXT)
    ax.set_xticks(x, [NAMES[b] for b in MC])
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    ax.set_ylabel("Accuracy")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.set_title("H4: how much a reasoning-free word-association solver scores", loc="left", color=TEXT, fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{OUT}/figures/association_shortcut.png", dpi=180)
    plt.close(fig)

    h2 = S["H2"]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    x = np.arange(len(ALL))
    w = 0.36
    for k, (name, key) in enumerate([("Gold answer is restraint or escalation", "restraint_gold_share"),
                                     ("Question asks for a judgment call", "judgment_stem_share")]):
        vals = [h2[key][b] for b in ALL]
        bars = ax.bar(x + (k - 0.5) * w, vals, w - 0.03, color=SERIES[k], label=name)
        for bx, v in zip(bars, vals):
            ax.text(bx.get_x() + bx.get_width() / 2, v + 0.003, f"{v:.1%}", ha="center", fontsize=8, color=TEXT)
    ax.set_xticks(x, [NAMES[b] for b in ALL], fontsize=9)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title("H2: the restraint gap (share of items; for PubMedQA, gold = 'maybe')", loc="left", color=TEXT, fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{OUT}/figures/restraint_gap.png", dpi=180)
    plt.close(fig)
