"""Generate English charts for complex-task + funnel results."""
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
    with open(os.path.join(HERE, "results_complex.json"), encoding="utf-8") as f:
        r = json.load(f)

    # Continual learning
    cont = {x["arch"]: x for x in r["continual"]}
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    names = ["PostNorm", "PreNorm"]
    forget = [cont[n]["forgetting"] for n in names]
    bars = ax.bar(names, forget, color=["#d62728", "#2e8b57"], alpha=0.85)
    for b, v in zip(bars, forget):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}",
                ha="center", fontweight="bold")
    ax.set_ylabel("Forgetting (accA before - after)")
    ax.set_title("Complex task (20D/10cls): Pre-Norm forgets slightly less")
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", alpha=0.3)
    save(fig, "chart_complex_continual.png")

    # Adversarial
    adv = {x["arch"]: x for x in r["adversarial"]}
    eps = [0.01, 0.05, 0.1, 0.3]
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for n, c in [("PostNorm", "#d62728"), ("PreNorm", "#2e8b57")]:
        accs = [adv[n]["eps"][str(e)] for e in eps]
        ax.plot(eps, accs, "o-", label=n, color=c)
    ax.set_xlabel("FGSM epsilon")
    ax.set_ylabel("Accuracy")
    ax.set_title("Complex task: Pre-Norm slightly more robust at eps=0.3")
    ax.legend()
    ax.grid(alpha=0.3)
    save(fig, "chart_complex_adversarial.png")

    # Funnel result (hardcoded from test_hybrid_funnel.py)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    s = [0.0, 0.3, 0.5, 0.7, 1.0]
    g = [0.1694, 0.1901, 0.2031, 0.2232, 0.3241]
    ax.plot(s, g, "o-", color="#1f77b4", lw=2)
    ax.axhline(0.9, color="red", ls=":", lw=1.5, label="0.9 target")
    ax.set_xlabel("Gate strength (funnel projection)")
    ax.set_ylabel("Gamma (last 6 layers)")
    ax.set_title("Compression Funnel: gate raises Gamma 0.17->0.32 only")
    ax.legend()
    ax.grid(alpha=0.3)
    save(fig, "chart_funnel.png")

    print("Done.", flush=True)


if __name__ == "__main__":
    main()
