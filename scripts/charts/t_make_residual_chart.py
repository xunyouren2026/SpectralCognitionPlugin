"""Generate English chart for residual-scaling experiment."""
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


def main():
    with open(os.path.join(HERE, "results_residual_scaling.json"),
              encoding="utf-8") as f:
        rows = json.load(f)
    alpha = [r["alpha"] for r in rows]
    gamma = [r["gamma"] for r in rows]
    test = [r["test_acc"] for r in rows]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(alpha, gamma, "o-", color="#1f77b4", lw=2, label="Gamma")
    ax.set_xlabel("Residual scaling alpha (h + alpha*block(h))")
    ax.set_ylabel("Mean Gamma", color="#1f77b4")
    ax.set_title("Residual Scaling: Gamma control range is small (~0.02)")
    ax.grid(alpha=0.3)

    ax2 = ax.twinx()
    ax2.plot(alpha, test, "s--", color="#d62728", lw=2, label="Test acc")
    ax2.set_ylabel("Test accuracy", color="#d62728")
    ax2.set_ylim(0.7, 1.0)

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="center right")

    path = os.path.join(OUT_DIR, "chart_residual_scaling.png")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {path}", flush=True)


if __name__ == "__main__":
    main()
