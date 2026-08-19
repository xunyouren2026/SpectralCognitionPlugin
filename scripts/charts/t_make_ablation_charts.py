"""Generate English charts for the ablation study."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "charts")
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({"font.size": 11, "axes.titlesize": 13,
                     "axes.labelsize": 12, "figure.dpi": 130})


def save(fig, name):
    path = os.path.join(OUT_DIR, name)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {path}", flush=True)


def main():
    with open(os.path.join(HERE, "results_ablation.json"), encoding="utf-8") as f:
        r = json.load(f)

    # [1] Depth scaling
    depth = r["depth"]
    blocks = [d["blocks"] for d in depth]
    post = [d["PostNorm"] for d in depth]
    pre = [d["PreNorm"] for d in depth]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(blocks, post, "o-", label="PostNorm", color="#d62728")
    ax.plot(blocks, pre, "s--", label="PreNorm", color="#2e8b57")
    ax.set_xlabel("Number of residual blocks (depth)")
    ax.set_ylabel("Mean Gamma")
    ax.set_title("Depth Scaling: both drop, PreNorm consistently lower")
    ax.legend()
    ax.grid(alpha=0.3)
    save(fig, "chart_ablation_depth.png")

    # [2] LayerNorm boundary
    ln = r["ln_boundary"]
    blocks_i = [x["block"] for x in ln]
    g_in = [x["in"] for x in ln]
    g_ln = [x["ln"] for x in ln]
    g_out = [x["out"] for x in ln]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(blocks_i, g_in, "o-", label="block input", color="#1f77b4")
    ax.plot(blocks_i, g_ln, "s--", label="after LayerNorm", color="#ff7f0e")
    ax.plot(blocks_i, g_out, "^:", label="block output", color="#2ca02c")
    ax.set_xlabel("Block index")
    ax.set_ylabel("Gamma")
    ax.set_title("LayerNorm reset effect is small (~0.03); Gamma rises near output")
    ax.legend()
    ax.grid(alpha=0.3)
    save(fig, "chart_ablation_ln.png")

    # [3] Residual ablation
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    labels = ["PreNorm\nresidual", "PreNorm\nno-residual"]
    vals = [0.3558, r["no_residual_gamma"]]
    bars = ax.bar(labels, vals, color=["#2e8b57", "#1f77b4"], alpha=0.85)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}",
                ha="center", fontweight="bold")
    ax.set_ylabel("Mean Gamma (12 blocks)")
    ax.set_title("Residual connection is the main driver of low Gamma")
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", alpha=0.3)
    save(fig, "chart_ablation_residual.png")

    print("Done.", flush=True)


if __name__ == "__main__":
    main()
