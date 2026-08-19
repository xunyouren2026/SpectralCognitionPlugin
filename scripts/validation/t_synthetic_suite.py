"""Synthetic-data test suite for the Spectral Cognition plugin.

Covers (all CPU-friendly, English output):
  P1-6  Spectral regularization: overfitting gap with/without reg
  P1-7  Noise-label robustness: gate benefit at 10/30/50% label noise
  P2-8  Initialization stability: Gamma variance across seeds
  P2-9  Token pruning boundary: accuracy retention vs keep_ratio

Usage: python test_synthetic_suite.py
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "spectral-cognition",
))

import torch
import torch.nn as nn
import torch.nn.functional as F

from modules import (
    SpectralCognitionPlugin,
    SpectralGate,
    spectral_regularization_loss,
    spectral_token_importance,
    SpectralTokenPruner,
)

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_synthetic.json")


class ResidualMLP(nn.Module):
    """Post-Norm style residual MLP (ResNet-like, Gamma ~ 0.9 expected)."""

    def __init__(self, d=64, n_blocks=3):
        super().__init__()
        self.input = nn.Linear(2, d)
        self.blocks = nn.ModuleList()
        for _ in range(n_blocks):
            self.blocks.append(
                nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
            )
        self.head = nn.Linear(d, 2)

    def forward(self, x):
        h = F.gelu(self.input(x))
        for b in self.blocks:
            h = h + b(h)
        return self.head(h)


def make_data(n=600, seed=0, noise_ratio=0.0):
    """Gaussian two-cluster dataset with optional label noise."""
    g = torch.Generator().manual_seed(seed)
    c1 = torch.randn(n // 2, 2, generator=g) + torch.tensor([2.0, 2.0])
    c2 = torch.randn(n // 2, 2, generator=g) - torch.tensor([2.0, 2.0])
    X = torch.cat([c1, c2], dim=0)
    y = torch.cat([torch.zeros(n // 2), torch.ones(n // 2)]).long()
    if noise_ratio > 0:
        perm = torch.randperm(n, generator=g)[: int(n * noise_ratio)]
        y[perm] = 1 - y[perm]
    return X, y


def train(model, X, y, steps=300, lr=1e-2, reg_lambda=0.0, plugin=None):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(steps):
        opt.zero_grad()
        out = model(X)
        loss = loss_fn(out, y)
        if reg_lambda > 0 and plugin is not None:
            loss = plugin.regularization_loss(loss, reg_lambda)
        loss.backward()
        opt.step()
    return model


def acc(model, X, y):
    return float((model(X).argmax(1) == y).float().mean().item())


def run_reg_test():
    """P1-6: spectral regularization vs overfitting gap."""
    print("\n[P1-6] Spectral regularization (overfitting gap)", flush=True)
    Xtr, ytr = make_data(600, seed=0)
    Xte, yte = make_data(600, seed=1)

    rows = []
    for reg in [0.0, 0.1, 1.0]:
        torch.manual_seed(42)
        model = ResidualMLP()
        plugin = SpectralCognitionPlugin(model, N_max=8, gate_strength=0.0)
        train(model, Xtr, ytr, reg_lambda=reg, plugin=plugin)
        plugin.close()
        a_tr = acc(model, Xtr, ytr)
        a_te = acc(model, Xte, yte)
        rows.append({"reg_lambda": reg, "train_acc": a_tr, "test_acc": a_te,
                     "gap": a_tr - a_te})
        print(f"  reg={reg:.1f}  train={a_tr:.4f}  test={a_te:.4f}  "
              f"gap={a_tr - a_te:+.4f}", flush=True)
    return rows


def run_noise_test():
    """P1-7: gate robustness under label noise."""
    print("\n[P1-7] Noise-label robustness (gate benefit)", flush=True)
    Xte, yte = make_data(600, seed=1)
    rows = []
    for noise in [0.1, 0.3, 0.5]:
        Xtr, ytr = make_data(600, seed=0, noise_ratio=noise)
        torch.manual_seed(42)
        model = ResidualMLP()
        plugin = SpectralCognitionPlugin(model, N_max=8, gate_strength=0.0)
        train(model, Xtr, ytr, plugin=plugin)
        base = acc(model, Xte, yte)
        plugin.enable_gate(strength=0.3)
        gated = acc(model, Xte, yte)
        plugin.disable_gate()
        plugin.close()
        rows.append({"noise": noise, "base_acc": base, "gated_acc": gated,
                     "delta": gated - base})
        print(f"  noise={noise:.0%}  base={base:.4f}  gated={gated:.4f}  "
              f"delta={gated - base:+.4f}", flush=True)
    return rows


def run_init_test():
    """P2-8: Gamma stability across random initializations."""
    print("\n[P2-8] Initialization stability (Gamma across seeds)", flush=True)
    X, y = make_data(600, seed=0)
    gammas = []
    for seed in range(5):
        torch.manual_seed(seed)
        model = ResidualMLP()
        plugin = SpectralCognitionPlugin(model, N_max=8, gate_strength=0.0)
        train(model, X, y, plugin=plugin)
        results = plugin.analyze(X, store_memory=False)
        gs = [g for _, g, _ in results.values()]
        gm = sum(gs) / len(gs)
        gammas.append(gm)
        plugin.close()
        print(f"  seed={seed}  Gamma={gm:.4f}", flush=True)
    mean = sum(gammas) / len(gammas)
    var = sum((g - mean) ** 2 for g in gammas) / len(gammas)
    print(f"  Gamma mean={mean:.4f}  std={var ** 0.5:.4f}", flush=True)
    return {"gammas": gammas, "mean": mean, "std": var ** 0.5}


def run_prune_test():
    """P2-9: token pruning boundary (accuracy retention vs keep_ratio)."""
    print("\n[P2-9] Token pruning boundary", flush=True)
    torch.manual_seed(0)
    # 30 core tokens (two clusters) + 70 noise tokens
    core = torch.cat([
        torch.randn(15, 64) * 0.5 + torch.tensor([3.0] * 64),
        torch.randn(15, 64) * 0.5 - torch.tensor([3.0] * 64),
    ], dim=0)
    noise = torch.randn(70, 64) * 3.0
    H = torch.cat([core, noise], dim=0)  # (100, 64)
    labels = torch.cat([torch.zeros(15), torch.ones(15),
                        torch.full((70,), 2)]).long()

    rows = []
    for ratio in [0.1, 0.3, 0.5, 0.7, 1.0]:
        if ratio >= 1.0:
            keep_idx = torch.arange(100)
            kept_core = 30
        else:
            pruner = SpectralTokenPruner(keep_ratio=ratio)
            keep_idx, scores, stats = pruner.prune(H)
            kept_core = int((keep_idx < 30).sum())
        core_retention = kept_core / 30.0
        rows.append({"keep_ratio": ratio, "kept_tokens": int(keep_idx.shape[0]),
                     "core_retention": core_retention})
        print(f"  keep_ratio={ratio:.1f}  kept={keep_idx.shape[0]:>3}/100  "
              f"core_retention={core_retention:.2f}", flush=True)
    return rows


def main():
    t0 = time.time()
    print("=" * 60, flush=True)
    print("Synthetic-data test suite (Spectral Cognition)", flush=True)
    print("=" * 60, flush=True)

    results = {
        "reg": run_reg_test(),
        "noise": run_noise_test(),
        "init": run_init_test(),
        "prune": run_prune_test(),
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved results -> {OUT}", flush=True)
    print(f"Total time: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
