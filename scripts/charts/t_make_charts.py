"""Generate English test charts for the Qwen / spectral-cognition test suite.

Reads results from the qwen_tests folder and writes PNG charts.

Usage: python make_charts.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "charts")
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "figure.dpi": 130,
})


def save(fig, name):
    path = os.path.join(OUT_DIR, name)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {path}", flush=True)


def chart_gamma_vs_seqlen():
    """Gamma mean vs sequence length: Qwen vs GPT-2."""
    qwen = {64: 0.1775, 128: 0.2142, 256: 0.2077, 512: 0.2057, 1024: 0.3094}
    gpt2 = {64: 0.2024, 256: 0.1693, 1024: 0.3066}
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(list(qwen), list(qwen.values()), "o-", label="Qwen2.5-0.5B (Pre-Norm)")
    ax.plot(list(gpt2), list(gpt2.values()), "s--", label="GPT-2 124M (Pre-Norm)")
    ax.axhline(0.9, color="red", ls=":", lw=1.5, label="Paper prediction (0.9)")
    ax.set_xlabel("Sequence length (tokens)")
    ax.set_ylabel("Mean Gamma (C-subspace energy ratio)")
    ax.set_title("Gamma vs Sequence Length: Pre-Norm LLMs stay low")
    ax.legend()
    ax.grid(alpha=0.3)
    save(fig, "chart_gamma_vs_seqlen.png")


def chart_architecture():
    """Architecture comparison: Post-Norm vs Pre-Norm Gamma."""
    labels = ["ResidualMLP\n(Post-Norm)", "Qwen2.5-0.5B\n(Pre-Norm)", "GPT-2 124M\n(Pre-Norm)"]
    vals = [0.9992, 0.2077, 0.1693]
    colors = ["#2e8b57", "#d62728", "#d62728"]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(labels, vals, color=colors, alpha=0.85)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}",
                ha="center", fontsize=12, fontweight="bold")
    ax.axhline(0.9, color="red", ls=":", lw=1.5, label="Paper prediction (0.9)")
    ax.set_ylabel("Mean Gamma")
    ax.set_title("Architecture Divide: Post-Norm vs Pre-Norm")
    ax.set_ylim(0, 1.15)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    save(fig, "chart_architecture_gamma.png")


def chart_gate_sweep():
    """Gate strength sweep: output coherence."""
    strengths = [0.01, 0.05, 0.10, 0.20, 0.30]
    # 0 = unchanged, 1 = changed but coherent, 2 = changed & incoherent
    effect = [0, 0, 1, 1, 2]
    labels = ["unchanged", "changed\n(coherent)", "changed\n(incoherent)"]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = ["#2e8b57", "#f0ad4e", "#d62728"]
    for s, e in zip(strengths, effect):
        ax.bar(s, e + 0.5, width=0.04, color=colors[e], alpha=0.85)
        ax.text(s, e + 0.62, f"{s:.2f}", ha="center", fontsize=10)
    ax.set_xticks(strengths)
    ax.set_xticklabels([f"{s:.2f}" for s in strengths])
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(labels)
    ax.set_xlabel("Gate strength")
    ax.set_ylabel("Effect on output")
    ax.set_title("Gate Strength Sweep on Qwen2.5-0.5B (safe range 0.01-0.05)")
    ax.set_ylim(0, 3)
    ax.grid(axis="y", alpha=0.3)
    save(fig, "chart_gate_sweep.png")


def chart_noise():
    """Noise-label robustness: base vs gated accuracy."""
    noise = [0.1, 0.3, 0.5]
    base = [0.9583, 0.7967, 0.5250]
    gated = [0.9333, 0.9150, 0.5733]
    x = range(len(noise))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(x, base, "o-", label="Baseline")
    ax.plot(x, gated, "s--", label="Spectral gate (0.3)")
    for i in x:
        d = gated[i] - base[i]
        ax.annotate(f"{d:+.3f}", (i, gated[i]), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=10,
                    color="#d62728" if d < 0 else "#2e8b57")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(n*100)}%" for n in noise])
    ax.set_xlabel("Label noise ratio")
    ax.set_ylabel("Test accuracy")
    ax.set_title("Gate Robustness under Label Noise (ResidualMLP)")
    ax.legend()
    ax.grid(alpha=0.3)
    save(fig, "chart_noise_robustness.png")


def chart_prune():
    """Token pruning boundary: core retention vs keep_ratio."""
    ratios = [0.1, 0.3, 0.5, 0.7, 1.0]
    retention = [0.33, 1.00, 1.00, 1.00, 1.00]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(ratios, retention, "o-", color="#2e8b57", lw=2)
    ax.axhline(1.0, color="gray", ls=":", lw=1)
    ax.axvline(0.3, color="red", ls="--", lw=1.5, label="Sweet spot: 0.3")
    ax.set_xlabel("Keep ratio")
    ax.set_ylabel("Core-token retention")
    ax.set_title("Token Pruning Boundary: keep_ratio=0.3 keeps all core tokens")
    ax.set_ylim(0, 1.1)
    ax.legend()
    ax.grid(alpha=0.3)
    save(fig, "chart_prune_boundary.png")


def chart_kv_memory():
    """KV cache memory: baseline vs SpectralKVCache."""
    seq = [64, 256, 1024, 4096]
    base = [6.42, 25.69, 102.76, 411.04]
    comp = [0.16, 0.37, 1.19, 4.49]
    x = range(len(seq))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar([i - 0.2 for i in x], base, width=0.4, label="Baseline KV", color="#888")
    ax.bar([i + 0.2 for i in x], comp, width=0.4, label="SpectralKVCache (0.3)",
           color="#2e8b57")
    for i in x:
        ax.text(i + 0.2, comp[i] + 8, f"{100*(1-comp[i]/base[i]):.1f}%",
                ha="center", fontsize=9, color="#2e8b57")
    ax.set_xticks(x)
    ax.set_xticklabels([str(s) for s in seq])
    ax.set_xlabel("Sequence length (tokens)")
    ax.set_ylabel("KV cache size (MB)")
    ax.set_title("KV Cache Memory: ~98% saved by spectral eviction")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    save(fig, "chart_kv_memory.png")


def chart_layer_hook():
    """Layer hooking comparison."""
    strat = ["A: all", "B: down+o", "C: last 6"]
    layers = [169, 48, 14]
    gamma = [0.6345, 0.6752, 0.6663]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax2 = ax.twinx()
    ax.bar(strat, layers, color="#888", alpha=0.7, label="Hooked layers")
    ax2.plot(strat, gamma, "o-", color="#d62728", lw=2, label="Gamma mean")
    ax.set_ylabel("Hooked layers")
    ax2.set_ylabel("Gamma mean")
    ax.set_title("Layer Hooking Strategy: B matches A with 3.5x fewer hooks")
    ax.legend(loc="upper left")
    ax2.legend(loc="upper right")
    ax.grid(alpha=0.3)
    save(fig, "chart_layer_hook.png")


def chart_perlayer():
    """Per-layer Gamma curve for Qwen at 256 tokens."""
    path = os.path.join(HERE, "perlayer_gamma.json")
    if not os.path.exists(path):
        print("  skip per-layer chart (no data)", flush=True)
        return
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    gammas = [d["gamma"] for d in data]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(range(len(gammas)), gammas, "-", color="#1f77b4", lw=1.2)
    ax.axhline(0.9, color="red", ls=":", lw=1.5, label="0.9 threshold")
    ax.set_xlabel("Hooked layer index (sorted by decoder depth)")
    ax.set_ylabel("Gamma")
    ax.set_title("Per-Layer Gamma: Qwen2.5-0.5B @ 256 tokens (mean=%.3f)" % (
        sum(gammas) / len(gammas)))
    ax.legend()
    ax.grid(alpha=0.3)
    save(fig, "chart_perlayer_gamma.png")


def main():
    print("Generating charts ...", flush=True)
    chart_gamma_vs_seqlen()
    chart_architecture()
    chart_gate_sweep()
    chart_noise()
    chart_prune()
    chart_kv_memory()
    chart_layer_hook()
    chart_perlayer()
    print("Done.", flush=True)


if __name__ == "__main__":
    main()
