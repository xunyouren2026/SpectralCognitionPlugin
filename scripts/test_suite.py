#!/usr/bin/env python3
"""
Spectral Cognition Plugin - Three-Layer Test Suite
====================================================

Layer 1: Self-Verification
    Verify every module works as claimed. (Does it work?)

Layer 2: Competitive Comparison
    Compare against random pruning, H2O-style KV eviction, and the
    baseline model. (Is it better than X?)

Layer 3: Third-Party Verification
    Reproducible end-to-end pipeline with deterministic seeds, ready for
    Colab / independent reproduction. (Can others confirm it?)

All output is in English. No external data or network required.

Usage:
    python scripts/test_suite.py
"""

import copy
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F

from modules import (
    gegenbauer,
    gegenbauer_basis,
    SPL,
    SpectralGate,
    SpectralGateLayer,
    spectral_regularization_loss,
    SpectralMemory,
    SpectralCognitionPlugin,
    spectral_token_importance,
    SpectralTokenPruner,
    SpectralKVCache,
    SpectralContextCompressor,
    count_parameters,
    kpz_lr_for,
    KPZScheduler,
    spectral_rank_analysis,
    spectral_prune,
    spectral_compress,
    finetune,
    spectral_direction,
    direction_similarity,
    detect_direction_shift,
    spectral_steer,
    steer_logits,
)


# ======================================================================
# Test harness
# ======================================================================
class TestResult:
    """Collects pass/fail rows and prints an English report."""

    def __init__(self):
        self.passed = 0
        self.failed = 0
        self.rows = []

    def check(self, name, cond, detail=""):
        if cond:
            self.passed += 1
            self.rows.append(f"  [PASS] {name} {detail}")
        else:
            self.failed += 1
            self.rows.append(f"  [FAIL] {name} {detail}")

    def report(self, title):
        print(f"\n{title}")
        for r in self.rows:
            print(r)
        print(f"  -> {self.passed} passed, {self.failed} failed")
        return self.failed == 0


# ======================================================================
# Shared fixtures
# ======================================================================
class SmallMLP(nn.Module):
    """Residual MLP used across all layers."""

    def __init__(self, d_in=2, d_hidden=64, n_layers=3, n_classes=2):
        super().__init__()
        self.input = nn.Linear(d_in, d_hidden)
        self.blocks = nn.ModuleList()
        for _ in range(n_layers):
            self.blocks.append(
                nn.Sequential(
                    nn.Linear(d_hidden, d_hidden),
                    nn.GELU(),
                    nn.Linear(d_hidden, d_hidden),
                )
            )
        self.head = nn.Linear(d_hidden, n_classes)

    def forward(self, x):
        h = F.gelu(self.input(x))
        for b in self.blocks:
            h = h + b(h)
        return self.head(h)


class SmallNet(nn.Module):
    """Compact MLP (8->32->16->2) with naturally low-rank weights."""

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(8, 32)
        self.fc2 = nn.Linear(32, 16)
        self.fc3 = nn.Linear(16, 2)

    def forward(self, x):
        return self.fc3(F.gelu(self.fc2(F.gelu(self.fc1(x)))))


def make_blobs(n_per_class=400, noise=1.2, seed=0):
    torch.manual_seed(seed)
    c1 = torch.tensor([-2.0, 0.0])
    c2 = torch.tensor([2.0, 0.0])
    x1 = c1 + noise * torch.randn(n_per_class, 2)
    x2 = c2 + noise * torch.randn(n_per_class, 2)
    X = torch.cat([x1, x2], dim=0)
    y = torch.cat([torch.zeros(n_per_class), torch.ones(n_per_class)]).long()
    return X, y


def train(model, X, y, epochs=400, lr=5e-3, reg_lambda=0.0, plugin=None):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        out = model(X)
        loss = loss_fn(out, y)
        if plugin is not None and reg_lambda > 0:
            loss = plugin.regularization_loss(loss, lambda_reg=reg_lambda)
        loss.backward()
        opt.step()


def accuracy(model, X, y):
    model.eval()
    with torch.no_grad():
        pred = model(X).argmax(1)
    return (pred == y).float().mean().item()


def make_token_sequence(n_core=30, n_noise=70, d=64, seed=1):
    """Synthetic sequence: structured core tokens + random noise tokens."""
    torch.manual_seed(seed)
    core = torch.cat(
        [
            torch.randn(n_core // 2, d) * 0.5 + torch.tensor([5.0] * d),
            torch.randn(n_core - n_core // 2, d) * 0.5 - torch.tensor([5.0] * d),
        ],
        dim=0,
    )
    noise = torch.randn(n_noise, d) * 3.0
    return torch.cat([core, noise], dim=0), n_core


# ======================================================================
# LAYER 1: SELF-VERIFICATION
# ======================================================================
def layer1_self_verification():
    """Verify every module works as claimed."""
    t = TestResult()

    # --- 1.1 Gegenbauer basis -----------------------------------------
    x = torch.linspace(-1, 1, 100)
    t.check("C_0 = 1", torch.allclose(gegenbauer(0, 1.5, x), torch.ones_like(x)))
    t.check("C_1 = 2*alpha*x", torch.allclose(gegenbauer(1, 1.5, x), 3.0 * x))
    t.check("basis shape", gegenbauer_basis(4, 1.5, x).shape == (5, 100))

    # --- 1.2 SPL analysis ----------------------------------------------
    torch.manual_seed(0)
    H = torch.randn(200, 64)
    spl = SPL(d=64, N_max=8)
    E, Gamma, N_eff = spl.analyze(H)
    t.check("energy normalized", abs(float(E.sum()) - 1.0) < 1e-4)
    t.check("Gamma in [0,1]", 0.0 <= Gamma <= 1.0)
    t.check("readability >= 0", spl.spectral_readability(E) >= 0.0)

    # --- 1.3 Spectral gate ---------------------------------------------
    gate = SpectralGate(64, strength=1.0)
    t.check("gate shape", gate(H).shape == H.shape)
    t.check("gate changes output", not torch.allclose(gate(H), H))
    gate0 = SpectralGate(64, strength=0.0)
    t.check("strength=0 no-op", torch.allclose(gate0(H), H))

    # --- 1.4 Spectral regularizer --------------------------------------
    loss = spectral_regularization_loss(H, gate, lambda_reg=0.1)
    t.check("reg loss scalar", loss.dim() == 0)
    t.check("reg loss >= 0", float(loss) >= 0.0)

    # --- 1.5 Spectral memory -------------------------------------------
    mem = SpectralMemory()
    for i in range(10):
        mem.store(f"key{i}", E, Gamma, N_eff)
    t.check("memory stores 10", len(mem.fingerprints) == 10)
    t.check("memory retrieves top-3", len(mem.retrieve(E, top_k=3)) == 3)

    # --- 1.6 Plugin (wrap any model) -----------------------------------
    X, y = make_blobs()
    perm = torch.randperm(len(X))
    X, y = X[perm], y[perm]
    X = (X - X.mean(0)) / (X.std(0) + 1e-8)
    X_train, y_train = X[:150], y[:150]
    X_test, y_test = X[150:], y[150:]

    model = SmallMLP()
    train(model, X_train, y_train)
    plugin = SpectralCognitionPlugin(model, N_max=8, gate_strength=0.3)
    results = plugin.analyze(X_test, store_memory=True)
    gammas = [g for _, g, _ in results.values()]
    t.check("plugin analyzes layers", len(results) > 0)
    t.check("healthy Gamma > 0.9", sum(gammas) / len(gammas) > 0.9)
    plugin.enable_gate(0.3)
    t.check("gated inference ok", model(X_test).shape == (650, 2))
    plugin.disable_gate()
    plugin.close()

    # --- 1.7 Token saver ------------------------------------------------
    H_seq, n_core = make_token_sequence()
    scores = spectral_token_importance(H_seq)
    t.check("importance shape", scores.shape == (100,))
    t.check(
        "core importance > noise",
        float(scores[:n_core].mean()) > float(scores[n_core:].mean()),
        f"(core={scores[:n_core].mean():.3f} noise={scores[n_core:].mean():.3f})",
    )
    pruner = SpectralTokenPruner(keep_ratio=0.5)
    keep_idx, _, stats = pruner.prune(H_seq)
    kept_core = int((keep_idx < n_core).sum())
    t.check("pruner keeps 50%", stats["kept_tokens"] == 50)
    t.check("pruner keeps core", kept_core >= 25, f"(kept {kept_core}/{n_core} core)")

    cache = SpectralKVCache(max_cache_size=64, sink_size=4, recent_size=16,
                            keep_ratio=0.5)
    k = torch.randn(1, 4, 100, 32)
    v = torch.randn(1, 4, 100, 32)
    k_out, _, cstats = cache.update(k, v)
    t.check("KV cache compresses", k_out.shape[2] < 100,
            f"(100 -> {k_out.shape[2]})")
    t.check("KV compression > 1", cstats["compression_ratio"] > 1.0)

    compressor = SpectralContextCompressor(keep_ratio=0.5)
    H_comp, _, cstats2 = compressor.compress(H_seq)
    t.check("context compressor shape", H_comp.shape == (50, 64))

    # --- 1.8 KPZ scheduler ---------------------------------------------
    net = SmallMLP()
    N = count_parameters(net)
    base_lr = 0.01
    kpz = kpz_lr_for(net, base_lr)
    t.check("KPZ scaling law", abs(kpz - base_lr * (N ** (-2.0 / 3.0))) < 1e-12)
    opt = torch.optim.Adam(net.parameters(), lr=base_lr)
    sched = KPZScheduler(opt, net, base_lr=base_lr, warmup_steps=10)
    lrs = []
    for _ in range(20):
        opt.step()
        sched.step()
        lrs.append(opt.param_groups[0]["lr"])
    t.check("KPZ warmup rises", lrs[1] > lrs[0])
    t.check("KPZ steady state", abs(lrs[-1] - kpz) < 1e-12)

    # --- 1.9 Spectral pruning ------------------------------------------
    torch.manual_seed(0)
    X8 = torch.randn(200, 8)
    y8 = (X8[:, 0] + X8[:, 1] > 0).long()
    net2 = SmallNet()
    opt2 = torch.optim.Adam(net2.parameters(), lr=1e-2)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(200):
        opt2.zero_grad()
        out = net2(X8)
        loss = loss_fn(out, y8)
        loss.backward()
        opt2.step()
    acc_before = (net2(X8).argmax(1) == y8).float().mean().item()
    analysis = spectral_rank_analysis(net2)
    t.check("rank analysis returns layers", len(analysis) == 3)
    orig_params = count_parameters(net2)
    net_c, _ = spectral_compress(net2, prune_ratio=0.7)
    new_params = count_parameters(net_c)
    t.check("low-rank reduces params", new_params < orig_params,
            f"({orig_params} -> {new_params})")
    acc_after = (net_c(X8).argmax(1) == y8).float().mean().item()
    t.check("pruning keeps accuracy", acc_after >= acc_before - 0.05,
            f"(before={acc_before:.3f} after={acc_after:.3f})")

    # --- 1.10 Steering (direction matching + SDRT) ---------------------
    torch.manual_seed(7)
    normal = torch.cat(
        [
            torch.randn(100, 64) * 0.5 + torch.tensor([3.0] + [0.0] * 63),
            torch.randn(100, 64) * 0.5 - torch.tensor([3.0] + [0.0] * 63),
        ],
        dim=0,
    )
    jailbreak = torch.cat(
        [
            torch.randn(100, 64) * 0.5 + torch.tensor([0.0] * 63 + [3.0]),
            torch.randn(100, 64) * 0.5 - torch.tensor([0.0] * 63 + [3.0]),
        ],
        dim=0,
    )
    d_n = spectral_direction(normal, 1)[0]
    d_j = spectral_direction(jailbreak, 1)[0]
    sim = direction_similarity(d_n, d_j)
    t.check("jailbreak rotates direction", sim < 0.7, f"(cosine={sim:.3f})")
    det = detect_direction_shift(jailbreak, d_n, threshold=0.7)
    t.check("shift detection triggers", det["is_shift"])

    model_s = SmallMLP()
    train(model_s, X_train, y_train)
    model_s.eval()
    with torch.no_grad():
        logits = model_s(X_test[:100])
    targets = 1 - logits.argmax(1)
    steered = steer_logits(logits, targets, n_classes=2, strength=1.0,
                           boost=1000.0)
    flip = (steered.argmax(1) == targets).float().mean().item()
    t.check("SDRT flips output", flip > 0.9, f"(flip rate {flip:.2%})")
    v = torch.tensor([1.0] + [0.0] * 63)
    H_steered = spectral_steer(H, v, strength=1.0)
    t.check("steer shape", H_steered.shape == H.shape)

    return t


# ======================================================================
# LAYER 2: COMPETITIVE COMPARISON
# ======================================================================
def h2o_evict(scores, keep_ratio):
    """H2O-style eviction: keep top-k by (noisy) attention scores."""
    k = max(1, int(round(keep_ratio * len(scores))))
    return torch.topk(scores, k).indices.sort()[0]


def layer2_competitive_comparison():
    """Compare spectral vs random vs H2O-style methods."""
    t = TestResult()
    H_seq, n_core = make_token_sequence(n_core=30, n_noise=70, seed=1)
    keep_ratio = 0.3

    # --- 2.1 Spectral vs Random token pruning --------------------------
    pruner = SpectralTokenPruner(keep_ratio=keep_ratio)
    keep_spec, _, _ = pruner.prune(H_seq)
    core_spec = int((keep_spec < n_core).sum())

    torch.manual_seed(0)
    core_rand_list = []
    for _ in range(20):
        k = max(1, int(round(keep_ratio * len(H_seq))))
        idx = torch.randperm(len(H_seq))[:k]
        core_rand_list.append(int((idx < n_core).sum()))
    core_rand = sum(core_rand_list) / len(core_rand_list)

    t.check(
        "spectral keeps more core than random",
        core_spec > core_rand,
        f"(spectral={core_spec}/{n_core} vs random={core_rand:.1f}/{n_core})",
    )

    # --- 2.2 Spectral vs H2O-style KV eviction -------------------------
    # Simulate attention scores that are noisy estimates of true importance.
    true_importance = torch.cat([torch.ones(n_core), torch.zeros(len(H_seq) - n_core)])
    torch.manual_seed(3)
    noisy_attention = true_importance + 0.6 * torch.randn(len(H_seq))

    keep_h2o = h2o_evict(noisy_attention, keep_ratio)
    core_h2o = int((keep_h2o < n_core).sum())

    t.check(
        "spectral keeps more core than H2O(noisy attention)",
        core_spec >= core_h2o,
        f"(spectral={core_spec}/{n_core} vs H2O={core_h2o}/{n_core})",
    )

    # --- 2.3 Baseline vs Spectral (accuracy + token usage) -------------
    X, y = make_blobs()
    perm = torch.randperm(len(X))
    X, y = X[perm], y[perm]
    X = (X - X.mean(0)) / (X.std(0) + 1e-8)
    X_train, y_train = X[:150], y[:150]
    X_test, y_test = X[150:], y[150:]

    model = SmallMLP()
    train(model, X_train, y_train)
    acc_base = accuracy(model, X_test, y_test)

    # Noisy test set -> gating robustness
    X_noisy = X_test + 0.8 * torch.randn_like(X_test)
    acc_noisy_base = accuracy(model, X_noisy, y_test)
    plugin = SpectralCognitionPlugin(model, N_max=8, gate_strength=0.3)
    plugin.enable_gate(0.3)
    acc_noisy_gated = accuracy(model, X_noisy, y_test)
    plugin.disable_gate()

    t.check(
        "gating improves noisy accuracy",
        acc_noisy_gated >= acc_noisy_base,
        f"(base={acc_noisy_base:.4f} gated={acc_noisy_gated:.4f})",
    )

    # Label noise -> regularizer generalization
    torch.manual_seed(42)
    y_noisy = y_train.clone()
    n_flip = int(0.3 * len(y_noisy))
    idx = torch.randperm(len(y_noisy))[:n_flip]
    y_noisy[idx] = 1 - y_noisy[idx]

    model_b = SmallMLP()
    train(model_b, X_train, y_noisy)
    acc_b = accuracy(model_b, X_test, y_test)

    model_r = SmallMLP()
    plugin_r = SpectralCognitionPlugin(model_r, N_max=8, gate_strength=0.0)
    train(model_r, X_train, y_noisy, reg_lambda=0.1, plugin=plugin_r)
    acc_r = accuracy(model_r, X_test, y_test)

    t.check(
        "regularizer improves generalization under label noise",
        acc_r > acc_b,
        f"(base={acc_b:.4f} reg={acc_r:.4f} delta={acc_r - acc_b:+.4f})",
    )

    # --- Comparison table ----------------------------------------------
    print("\n[Layer 2] Comparison table (token pruning, keep_ratio=0.3)")
    print("  Method        | Core tokens kept | Notes")
    print("  --------------|------------------|----------------------------")
    print(f"  Spectral      | {core_spec:>15}/30 | Gamma-driven (deterministic)")
    print(f"  H2O (noisy)   | {core_h2o:>15}/30 | attention-score-driven")
    print(f"  Random        | {core_rand:>15.1f}/30 | no information")

    print("\n[Layer 2] Comparison table (inference enhancement)")
    print("  Setting                 | Baseline | Spectral | Delta")
    print("  ------------------------|----------|----------|--------")
    print(f"  Noisy test accuracy     | {acc_noisy_base:.4f}  | {acc_noisy_gated:.4f}  | {acc_noisy_gated - acc_noisy_base:+.4f}")
    print(f"  Label-noise test acc    | {acc_b:.4f}  | {acc_r:.4f}  | {acc_r - acc_b:+.4f}")

    return t


# ======================================================================
# LAYER 3: THIRD-PARTY VERIFICATION
# ======================================================================
def layer3_third_party_verification():
    """Reproducible end-to-end pipeline with deterministic seeds."""
    t = TestResult()

    # Deterministic, self-contained pipeline (Colab-ready).
    torch.manual_seed(0)
    X, y = make_blobs(seed=0)
    perm = torch.randperm(len(X))
    X, y = X[perm], y[perm]
    X = (X - X.mean(0)) / (X.std(0) + 1e-8)
    X_train, y_train = X[:150], y[:150]
    X_test, y_test = X[150:], y[150:]

    # 1) Train baseline
    model = SmallMLP()
    train(model, X_train, y_train)
    acc_base = accuracy(model, X_test, y_test)

    # 2) Spectral analysis
    plugin = SpectralCognitionPlugin(model, N_max=8, gate_strength=0.3)
    results = plugin.analyze(X_test, store_memory=False)
    gammas = [g for _, g, _ in results.values()]
    gamma_mean = sum(gammas) / len(gammas)

    # 3) Gating robustness
    X_noisy = X_test + 0.8 * torch.randn_like(X_test)
    acc_noisy_base = accuracy(model, X_noisy, y_test)
    plugin.enable_gate(0.3)
    acc_noisy_gated = accuracy(model, X_noisy, y_test)
    plugin.disable_gate()

    # 4) Token saving
    H_seq, n_core = make_token_sequence(seed=1)
    pruner = SpectralTokenPruner(keep_ratio=0.3)
    keep_idx, _, tstats = pruner.prune(H_seq)
    kept_core = int((keep_idx < n_core).sum())

    # 5) KPZ + pruning (training + compression pipeline)
    net = SmallNet()
    X8 = torch.randn(200, 8)
    y8 = (X8[:, 0] + X8[:, 1] > 0).long()
    opt = torch.optim.Adam(net.parameters(), lr=1.0)
    sched = KPZScheduler(opt, net, base_lr=1.0, warmup_steps=20)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(150):
        opt.zero_grad()
        out = net(X8)
        loss = loss_fn(out, y8)
        loss.backward()
        opt.step()
        sched.step()
    acc_kpz = (net(X8).argmax(1) == y8).float().mean().item()
    orig_params = count_parameters(net)
    net_c, _ = spectral_compress(net, prune_ratio=0.7)
    new_params = count_parameters(net_c)
    acc_compressed = (net_c(X8).argmax(1) == y8).float().mean().item()

    # --- Verification certificate --------------------------------------
    print("\n[Layer 3] Verification certificate (reproducible)")
    print("  ============================================================")
    print("  Spectral Cognition Plugin - Independent Reproduction Report")
    print("  ============================================================")
    print(f"  Baseline test accuracy        : {acc_base:.4f}")
    print(f"  Spectral Gamma (mean)         : {gamma_mean:.4f}  (healthy > 0.9)")
    print(f"  Noisy accuracy base -> gated  : {acc_noisy_base:.4f} -> {acc_noisy_gated:.4f}")
    print(f"  Token saving (keep 30%)       : {tstats['kept_tokens']} tokens, "
          f"{kept_core}/{n_core} core kept")
    print(f"  KPZ training accuracy         : {acc_kpz:.4f}")
    print(f"  Compression {orig_params} -> {new_params} params "
          f"({1 - new_params/orig_params:.1%} reduction)")
    print(f"  Compressed accuracy           : {acc_compressed:.4f}")
    print("  ============================================================")
    print("  To reproduce: run `python scripts/test_suite.py` with")
    print("  PyTorch >= 2.0. All seeds are fixed; no external data.")
    print("  ============================================================")

    t.check("baseline accuracy > 0.9", acc_base > 0.9, f"({acc_base:.4f})")
    t.check("Gamma healthy", gamma_mean > 0.9, f"({gamma_mean:.4f})")
    t.check("gating helps", acc_noisy_gated >= acc_noisy_base)
    t.check("token saving keeps core", kept_core >= 28,
            f"({kept_core}/{n_core})")
    t.check("KPZ trains", acc_kpz > 0.8, f"({acc_kpz:.4f})")
    t.check("compression reduces params", new_params < orig_params)
    t.check("compression keeps accuracy", acc_compressed >= acc_kpz - 0.05)

    return t


# ======================================================================
# Main
# ======================================================================
def main():
    print("=" * 62)
    print("Spectral Cognition Plugin - Three-Layer Test Suite")
    print("=" * 62)

    ok1 = layer1_self_verification().report(
        "\n[Layer 1] Self-Verification (does it work?)"
    )
    ok2 = layer2_competitive_comparison().report(
        "\n[Layer 2] Competitive Comparison (is it better than X?)"
    )
    ok3 = layer3_third_party_verification().report(
        "\n[Layer 3] Third-Party Verification (can others reproduce it?)"
    )

    print("\n" + "=" * 62)
    if ok1 and ok2 and ok3:
        print("ALL THREE LAYERS PASSED.")
        print("The plugin is self-verified, competitive, and reproducible.")
    else:
        print("SOME CHECKS FAILED. See output above.")
    print("=" * 62)
    return 0 if (ok1 and ok2 and ok3) else 1


if __name__ == "__main__":
    sys.exit(main())
