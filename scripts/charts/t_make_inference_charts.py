"""Generate English charts for architecture inference verification."""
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
    with open(os.path.join(HERE, "results_inference.json"), encoding="utf-8") as f:
        r = json.load(f)

    # [1] Continual learning forgetting
    cont = {x["arch"]: x for x in r["continual"]}
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    names = ["PostNorm", "PreNorm"]
    forget = [cont[n]["forgetting"] for n in names]
    bars = ax.bar(names, forget, color=["#d62728", "#2e8b57"], alpha=0.85)
    for b, v in zip(bars, forget):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}",
                ha="center", fontweight="bold")
    ax.set_ylabel("Forgetting (accA before - after)")
    ax.set_title("Continual Learning: Pre-Norm forgets slightly less")
    ax.set_ylim(0, 0.7)
    ax.grid(axis="y", alpha=0.3)
    save(fig, "chart_continual_forgetting.png")

    # [2] Adversarial robustness
    adv = {x["arch"]: x for x in r["adversarial"]}
    eps = [0.01, 0.05, 0.1, 0.3]
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for n, c in [("PostNorm", "#d62728"), ("PreNorm", "#2e8b57")]:
        accs = [adv[n]["eps"][str(e)] for e in eps]
        ax.plot(eps, accs, "o-", label=n, color=c)
    ax.set_xlabel("FGSM epsilon")
    ax.set_ylabel("Accuracy")
    ax.set_title("Adversarial Robustness: no clear divide on simple task")
    ax.legend()
    ax.grid(alpha=0.3)
    save(fig, "chart_adversarial.png")

    # [3] Fine-tuning retention
    ft = {x["arch"]: x for x in r["finetune"]}
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ret = [ft[n]["retention"] for n in names]
    bars = ax.bar(names, ret, color=["#d62728", "#2e8b57"], alpha=0.85)
    for b, v in zip(bars, ret):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}",
                ha="center", fontweight="bold")
    ax.set_ylabel("Task-A retention after fine-tune on B")
    ax.set_title("Fine-tuning Stability: Pre-Norm retains 2.2x more")
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", alpha=0.3)
    save(fig, "chart_finetune_retention.png")

    print("Done.", flush=True)


if __name__ == "__main__":
    main()
