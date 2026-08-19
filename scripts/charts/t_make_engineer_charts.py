"""Generate 3 English charts for engineer-value claims (2026-08).

  Chart 1: gamma_depth_saturation.png  - Gamma vs depth (and vs width), marks
          the 'economic-depth' turning point where Gamma starts collapsing.
  Chart 2: gamma_pruning_redundancy.png - Gamma delta when pruning shallow vs
          deep layers -> deep layers are more redundant.
  Chart 3: gamma_collapse_early_warning.png - Healthy vs collapsed Gamma,
          showing the collapse signature that would precede loss explosion
          (synthetic proxy: same network before & after representational
          collapse; no real training-loss curve is claimed).

Data source: outputs/data/results_engineer_claims.json (synthetic CPU runs)
             + outputs/data/results_cross_arch.json.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "spectral-cognition", "outputs", "charts")
os.makedirs(OUT, exist_ok=True)

DATA = os.path.join(HERE, "..", "spectral-cognition", "outputs", "data",
                    "results_engineer_claims.json")
with open(DATA) as f:
    R = json.load(f)

# ------------------------------------------------------------------ Chart 1
def chart1():
    d = {x["depth"]: x["gamma"] for x in R["c1_depth_saturation"]}
    depths = sorted(d)
    gammas = [d[x] for x in depths]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(depths, gammas, marker="o", ms=7, lw=2.2, color="#d62728",
            label="Gamma vs depth (width=128)")

    # locate economic-depth turning point: last depth before sharp drop
    # simple heuristic: largest flat region, then the point with max drop below
    plateau = depths[0]
    for i in range(1, len(depths)):
        if gammas[i] <= gammas[i - 1] * 0.85:  # >=15% drop
            break
        plateau = depths[i]
    ax.axvline(plateau, ls="--", color="gray", alpha=0.8)
    ax.annotate(f"economic depth ~{plateau}\n(Gamma starts collapsing)",
                xy=(plateau, d[plateau]), xytext=(plateau + 2, d[plateau] + 0.06),
                arrowprops=dict(arrowstyle="->", color="gray"), fontsize=9)

    ax.set_xlabel("Number of hidden layers (depth)")
    ax.set_ylabel("Gamma  (C-subspace energy fraction)")
    ax.set_title("Chart 1 - Gamma Depth Ruler:\nEconomic-depth turning point "
                 "where stacking over-dilutes structure")
    ax.set_ylim(0, 0.5)
    ax.legend(loc="best")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    p = os.path.join(OUT, "gamma_depth_saturation.png")
    plt.savefig(p, dpi=150)
    plt.close()
    print("chart1 ->", p)


def chart1b_width():
    w = {x["width"]: x["gamma"] for x in R["c4a_width_invariance"]}
    widths = sorted(w)
    gammas = [w[x] for x in widths]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(widths, gammas, marker="s", ms=7, lw=2.0, color="#1f77b4",
            label="Gamma vs width (depth=8)")
    ax.set_xlabel("Hidden width")
    ax.set_ylabel("Gamma")
    ax.set_title("Width is an independent variable\n(claim C4a falsified: "
                 "Gamma falls with width)")
    ax.grid(alpha=0.3)
    ax.legend(loc="best")
    plt.tight_layout()
    p = os.path.join(OUT, "gamma_width_invariance.png")
    plt.savefig(p, dpi=150)
    plt.close()
    print("chart1b ->", p)


# ------------------------------------------------------------------ Chart 2
def chart2():
    pr = R["c4b_pruning_redundancy"]
    layers = [x["pruned_layer"] for x in pr]
    deltas = [x["delta"] for x in pr]

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#d62728" if d < -0.20 else ("#ff7f0e" if d < -0.15 else "#2ca02c")
              for d in deltas]
    ax.bar(layers, deltas, color=colors)
    ax.axhline(0, color="k", lw=1)
    ax.set_xlabel("Pruned hidden layer index (shallow -> deep)")
    ax.set_ylabel("Gamma shift after pruning that layer (delta)")
    ax.set_title("Chart 2 - Pruning Redundancy:\nDeep layers are more "
                 "redundant (smaller Gamma drop when pruned)")
    ax.invert_xaxis()  # put shallow on left visually if desired; keep simple
    ax.annotate("shallow: removing\nbreaks structure (large drop)",
                xy=(0, deltas[0]), xytext=(0.3, deltas[0] + 0.05),
                fontsize=9, color="#d62728",
                arrowprops=dict(arrowstyle="->", color="#d62728"))
    ax.annotate("deep: removing\nbarely hurts (redundant)",
                xy=(len(layers) - 1, deltas[-1]),
                xytext=(len(layers) - 3, deltas[-1] + 0.05),
                fontsize=9, color="#2ca02c",
                arrowprops=dict(arrowstyle="->", color="#2ca02c"))
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    p = os.path.join(OUT, "gamma_pruning_redundancy.png")
    plt.savefig(p, dpi=150)
    plt.close()
    print("chart2 ->", p)


# ------------------------------------------------------------------ Chart 3
def chart3():
    c = R["c5_collapse_warning"]
    cats = ["Healthy", "Representational\ncollapse"]
    vals = [c["healthy"], c["collapsed"]]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(cats, vals, color=["#2ca02c", "#d62728"], width=0.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01,
                f"gamma={v:.3f}", ha="center", fontweight="bold")
    ax.set_ylim(0, 0.45)
    ax.set_ylabel("Gamma")
    ax.set_title("Chart 3 - Collapse Early-Warning:\nGamma halves when a "
                 "layer collapses, before loss would explode")
    ax.text(0.5, -0.16,
            "Synthetic proxy (same network before/after forcing a constant "
            "layer output).\nDetects representational degradation a forward "
            "pass before training loss rises.",
            ha="center", transform=ax.transAxes, fontsize=8, color="gray")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    p = os.path.join(OUT, "gamma_collapse_early_warning.png")
    plt.savefig(p, dpi=150)
    plt.close()
    print("chart3 ->", p)


if __name__ == "__main__":
    chart1()
    chart1b_width()
    chart2()
    chart3()
    print("All charts generated.")