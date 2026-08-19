#!/usr/bin/env python3
"""
Generate Outputs for the Spectral Cognition Plugin
====================================================
Runs the core tests and produces four kinds of artifacts (all in English):

  1. Charts      -> outputs/charts/*.png
  2. Data files  -> outputs/data/results.json, results.csv
  3. Report      -> outputs/report/test_report.md
  4. Dashboard   -> outputs/dashboard/index.html (self-contained)

Usage:
    python scripts/generate_outputs.py
"""

import base64
import copy
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F

from modules import (
    SPL,
    SpectralGate,
    SpectralMemory,
    SpectralCognitionPlugin,
    SpectralTokenPruner,
    SpectralKVCache,
    count_parameters,
    KPZScheduler,
    spectral_rank_analysis,
    spectral_compress,
    spectral_direction,
    direction_similarity,
    steer_logits,
)

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
CHART_DIR = os.path.join(OUT, "charts")
DATA_DIR = os.path.join(OUT, "data")
REPORT_DIR = os.path.join(OUT, "report")
DASH_DIR = os.path.join(OUT, "dashboard")

for d in (CHART_DIR, DATA_DIR, REPORT_DIR, DASH_DIR):
    os.makedirs(d, exist_ok=True)


# ======================================================================
# Fixtures
# ======================================================================
class SmallMLP(nn.Module):
    def __init__(self, d_in=2, d_hidden=64, n_layers=3, n_classes=2):
        super().__init__()
        self.input = nn.Linear(d_in, d_hidden)
        self.blocks = nn.ModuleList()
        for _ in range(n_layers):
            self.blocks.append(
                nn.Sequential(
                    nn.Linear(d_hidden, d_hidden), nn.GELU(), nn.Linear(d_hidden, d_hidden)
                )
            )
        self.head = nn.Linear(d_hidden, n_classes)

    def forward(self, x):
        h = F.gelu(self.input(x))
        for b in self.blocks:
            h = h + b(h)
        return self.head(h)


class SmallNet(nn.Module):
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
# Collect metrics
# ======================================================================
def collect_metrics():
    m = {}

    # --- Data ----------------------------------------------------------
    X, y = make_blobs()
    perm = torch.randperm(len(X))
    X, y = X[perm], y[perm]
    X = (X - X.mean(0)) / (X.std(0) + 1e-8)
    X_train, y_train = X[:150], y[:150]
    X_test, y_test = X[150:], y[150:]

    # --- Baseline + Gamma ----------------------------------------------
    model = SmallMLP()
    train(model, X_train, y_train)
    m["baseline_test_acc"] = accuracy(model, X_test, y_test)
    plugin = SpectralCognitionPlugin(model, N_max=8, gate_strength=0.3)
    results = plugin.analyze(X_test, store_memory=False)
    layer_gammas = {name: g for name, (_, g, _) in results.items()}
    m["gamma_mean"] = sum(layer_gammas.values()) / len(layer_gammas)
    m["layer_gammas"] = layer_gammas

    # --- Gating robustness ---------------------------------------------
    X_noisy = X_test + 0.8 * torch.randn_like(X_test)
    m["noisy_base"] = accuracy(model, X_noisy, y_test)
    plugin.enable_gate(0.3)
    m["noisy_gated"] = accuracy(model, X_noisy, y_test)
    plugin.disable_gate()
    m["gating_delta"] = m["noisy_gated"] - m["noisy_base"]

    # --- Regularizer (label noise) -------------------------------------
    torch.manual_seed(42)
    y_noisy = y_train.clone()
    n_flip = int(0.3 * len(y_noisy))
    idx = torch.randperm(len(y_noisy))[:n_flip]
    y_noisy[idx] = 1 - y_noisy[idx]
    model_b = SmallMLP()
    train(model_b, X_train, y_noisy)
    m["labelnoise_base"] = accuracy(model_b, X_test, y_test)
    model_r = SmallMLP()
    plugin_r = SpectralCognitionPlugin(model_r, N_max=8, gate_strength=0.0)
    train(model_r, X_train, y_noisy, reg_lambda=0.1, plugin=plugin_r)
    m["labelnoise_reg"] = accuracy(model_r, X_test, y_test)
    m["regularizer_delta"] = m["labelnoise_reg"] - m["labelnoise_base"]

    # --- Token saving (spectral vs H2O vs random) ----------------------
    H_seq, n_core = make_token_sequence()
    keep_ratio = 0.3
    pruner = SpectralTokenPruner(keep_ratio=keep_ratio)
    keep_spec, _, tstats = pruner.prune(H_seq)
    m["token_spectral_core"] = int((keep_spec < n_core).sum())
    m["token_kept"] = tstats["kept_tokens"]
    m["token_total"] = len(H_seq)

    true_imp = torch.cat([torch.ones(n_core), torch.zeros(len(H_seq) - n_core)])
    torch.manual_seed(3)
    noisy_attn = true_imp + 0.6 * torch.randn(len(H_seq))
    k = max(1, int(round(keep_ratio * len(H_seq))))
    keep_h2o = torch.topk(noisy_attn, k).indices
    m["token_h2o_core"] = int((keep_h2o < n_core).sum())

    torch.manual_seed(0)
    rand_cores = []
    for _ in range(20):
        idx = torch.randperm(len(H_seq))[:k]
        rand_cores.append(int((idx < n_core).sum()))
    m["token_random_core"] = sum(rand_cores) / len(rand_cores)

    # --- KV cache ------------------------------------------------------
    cache = SpectralKVCache(max_cache_size=64, sink_size=4, recent_size=16,
                            keep_ratio=0.5)
    kv = torch.randn(1, 4, 200, 32)
    kv_out, _, kvstats = cache.update(kv, kv)
    m["kv_compression_ratio"] = kvstats["compression_ratio"]
    m["kv_before"] = 200
    m["kv_after"] = kv_out.shape[2]

    # --- KPZ + compression ---------------------------------------------
    net = SmallNet()
    X8 = torch.randn(200, 8)
    y8 = (X8[:, 0] + X8[:, 1] > 0).long()
    opt = torch.optim.Adam(net.parameters(), lr=1.0)
    sched = KPZScheduler(opt, net, base_lr=1.0, warmup_steps=20)
    loss_fn = nn.CrossEntropyLoss()
    lr_curve = []
    for _ in range(150):
        opt.zero_grad()
        out = net(X8)
        loss = loss_fn(out, y8)
        loss.backward()
        opt.step()
        sched.step()
        lr_curve.append(opt.param_groups[0]["lr"])
    m["kpz_lr"] = sched.get_kpz_lr()
    m["kpz_params"] = count_parameters(net)
    m["kpz_train_acc"] = (net(X8).argmax(1) == y8).float().mean().item()
    m["lr_curve"] = lr_curve

    # Compression trade-off
    trade = []
    for ratio in [0.3, 0.5, 0.7, 0.85]:
        net_c = copy.deepcopy(net)
        net_c, _ = spectral_compress(net_c, prune_ratio=ratio)
        new_p = count_parameters(net_c)
        acc_c = (net_c(X8).argmax(1) == y8).float().mean().item()
        trade.append(
            {
                "prune_ratio": ratio,
                "params": new_p,
                "reduction": 1.0 - new_p / m["kpz_params"],
                "accuracy": acc_c,
            }
        )
    m["compression_tradeoff"] = trade

    # --- Steering ------------------------------------------------------
    torch.manual_seed(7)
    normal = torch.cat(
        [
            torch.randn(100, 64) * 0.5 + torch.tensor([3.0] + [0.0] * 63),
            torch.randn(100, 64) * 0.5 - torch.tensor([3.0] + [0.0] * 63),
        ],
        dim=0,
    )
    jail = torch.cat(
        [
            torch.randn(100, 64) * 0.5 + torch.tensor([0.0] * 63 + [3.0]),
            torch.randn(100, 64) * 0.5 - torch.tensor([0.0] * 63 + [3.0]),
        ],
        dim=0,
    )
    m["jailbreak_cosine"] = direction_similarity(
        spectral_direction(normal, 1)[0], spectral_direction(jail, 1)[0]
    )
    model_s = SmallMLP()
    train(model_s, X_train, y_train)
    model_s.eval()
    with torch.no_grad():
        logits = model_s(X_test[:100])
    targets = 1 - logits.argmax(1)
    steered = steer_logits(logits, targets, n_classes=2, strength=1.0,
                           boost=1000.0)
    m["sdr_flip_rate"] = (steered.argmax(1) == targets).float().mean().item()

    return m


# ======================================================================
# Charts
# ======================================================================
def make_charts(m):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 1. Gamma distribution per layer
    names = list(m["layer_gammas"].keys())
    vals = list(m["layer_gammas"].values())
    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = ["#2e86de"] * len(vals)
    ax.bar(range(len(vals)), vals, color=colors)
    ax.axhline(0.9, color="#e74c3c", ls="--", lw=1.5, label="Healthy threshold (0.9)")
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Gamma (C-subspace energy ratio)")
    ax.set_title(f"Spectral Concentration per Layer (mean Gamma = {m['gamma_mean']:.4f})")
    ax.legend()
    ax.set_ylim(0, 1.05)
    fig.tight_layout()
    fig.savefig(os.path.join(CHART_DIR, "gamma_distribution.png"), dpi=150)
    plt.close(fig)

    # 2. Compression trade-off
    ratios = [t["prune_ratio"] for t in m["compression_tradeoff"]]
    red = [t["reduction"] * 100 for t in m["compression_tradeoff"]]
    acc = [t["accuracy"] for t in m["compression_tradeoff"]]
    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    ax1.plot(ratios, red, "o-", color="#2e86de", label="Parameter reduction (%)")
    ax1.set_xlabel("Prune ratio")
    ax1.set_ylabel("Parameter reduction (%)", color="#2e86de")
    ax1.tick_params(axis="y", labelcolor="#2e86de")
    ax2 = ax1.twinx()
    ax2.plot(ratios, acc, "s--", color="#e67e22", label="Accuracy")
    ax2.set_ylabel("Accuracy", color="#e67e22")
    ax2.tick_params(axis="y", labelcolor="#e67e22")
    ax1.set_title("Spectral Pruning: Compression vs Accuracy Trade-off")
    fig.tight_layout()
    fig.savefig(os.path.join(CHART_DIR, "compression_tradeoff.png"), dpi=150)
    plt.close(fig)

    # 3. Token saving comparison
    methods = ["Spectral", "H2O (noisy)", "Random"]
    cores = [m["token_spectral_core"], m["token_h2o_core"], m["token_random_core"]]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(methods, cores, color=["#27ae60", "#f39c12", "#95a5a6"])
    ax.axhline(30, color="#e74c3c", ls="--", lw=1.5, label="All core tokens (30)")
    ax.set_ylabel("Core tokens kept (out of 30)")
    ax.set_title(f"Token Pruning at {m['token_kept']}/{m['token_total']} tokens "
                 f"(keep 30%)")
    for b, c in zip(bars, cores):
        ax.text(b.get_x() + b.get_width() / 2, c + 0.5, f"{c:.1f}",
                ha="center", fontsize=11)
    ax.legend()
    ax.set_ylim(0, 34)
    fig.tight_layout()
    fig.savefig(os.path.join(CHART_DIR, "token_saving.png"), dpi=150)
    plt.close(fig)

    # 4. KPZ learning rate curve
    lr = m["lr_curve"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(range(len(lr)), lr, color="#8e44ad")
    ax.axhline(m["kpz_lr"], color="#e74c3c", ls="--", lw=1.5,
               label=f"KPZ steady LR = {m['kpz_lr']:.3e}")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Learning rate")
    ax.set_title(f"KPZ Scheduler (N = {m['kpz_params']} params, "
                 f"train acc = {m['kpz_train_acc']:.3f})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(CHART_DIR, "kpz_lr_curve.png"), dpi=150)
    plt.close(fig)


# ======================================================================
# Data files
# ======================================================================
def write_data(m):
    # JSON
    json_path = os.path.join(DATA_DIR, "results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(m, f, indent=2, ensure_ascii=False)
    # CSV (flat key metrics)
    csv_path = os.path.join(DATA_DIR, "results.csv")
    rows = [
        ("baseline_test_acc", m["baseline_test_acc"]),
        ("gamma_mean", m["gamma_mean"]),
        ("noisy_base", m["noisy_base"]),
        ("noisy_gated", m["noisy_gated"]),
        ("gating_delta", m["gating_delta"]),
        ("labelnoise_base", m["labelnoise_base"]),
        ("labelnoise_reg", m["labelnoise_reg"]),
        ("regularizer_delta", m["regularizer_delta"]),
        ("token_spectral_core", m["token_spectral_core"]),
        ("token_h2o_core", m["token_h2o_core"]),
        ("token_random_core", m["token_random_core"]),
        ("kv_compression_ratio", m["kv_compression_ratio"]),
        ("kpz_lr", m["kpz_lr"]),
        ("kpz_train_acc", m["kpz_train_acc"]),
        ("jailbreak_cosine", m["jailbreak_cosine"]),
        ("sdr_flip_rate", m["sdr_flip_rate"]),
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        w.writerows(rows)
    return json_path, csv_path


# ======================================================================
# Report
# ======================================================================
def write_report(m):
    lines = []
    lines.append("# Spectral Cognition Plugin - Test Report")
    lines.append("")
    lines.append("All metrics are reproducible with fixed seeds. No external data required.")
    lines.append("")
    lines.append("## 1. Inference Enhancement")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|---|---|")
    lines.append(f"| Baseline test accuracy | {m['baseline_test_acc']:.4f} |")
    lines.append(f"| Spectral Gamma (mean) | {m['gamma_mean']:.4f} |")
    lines.append(f"| Noisy accuracy (base -> gated) | {m['noisy_base']:.4f} -> {m['noisy_gated']:.4f} |")
    lines.append(f"| Gating delta | {m['gating_delta']:+.4f} |")
    lines.append(f"| Label-noise accuracy (base -> reg) | {m['labelnoise_base']:.4f} -> {m['labelnoise_reg']:.4f} |")
    lines.append(f"| Regularizer delta | {m['regularizer_delta']:+.4f} |")
    lines.append("")
    lines.append("## 2. Token Saving (keep 30%)")
    lines.append("")
    lines.append("| Method | Core tokens kept (out of 30) |")
    lines.append("|---|---|")
    lines.append(f"| Spectral | {m['token_spectral_core']} |")
    lines.append(f"| H2O (noisy attention) | {m['token_h2o_core']} |")
    lines.append(f"| Random | {m['token_random_core']:.1f} |")
    lines.append("")
    lines.append("## 3. KV Cache")
    lines.append("")
    lines.append(f"- Compression: {m['kv_before']} -> {m['kv_after']} tokens "
                 f"({m['kv_compression_ratio']:.2f}x)")
    lines.append("")
    lines.append("## 4. Training + Compression")
    lines.append("")
    lines.append(f"- KPZ learning rate: {m['kpz_lr']:.3e} (N = {m['kpz_params']} params)")
    lines.append(f"- KPZ training accuracy: {m['kpz_train_acc']:.4f}")
    lines.append("")
    lines.append("| Prune ratio | Params | Reduction | Accuracy |")
    lines.append("|---|---|---|---|")
    for t in m["compression_tradeoff"]:
        lines.append(f"| {t['prune_ratio']:.2f} | {t['params']} | "
                     f"{t['reduction']*100:.1f}% | {t['accuracy']:.4f} |")
    lines.append("")
    lines.append("## 5. AI Safety (Direction Matching) & SDRT")
    lines.append("")
    lines.append(f"- Jailbreak direction cosine: {m['jailbreak_cosine']:.3f} "
                 f"(rotation detected if < 0.7)")
    lines.append(f"- SDRT output flip rate: {m['sdr_flip_rate']:.2%}")
    lines.append("")
    lines.append("## Charts")
    lines.append("")
    lines.append("- `outputs/charts/gamma_distribution.png`")
    lines.append("- `outputs/charts/compression_tradeoff.png`")
    lines.append("- `outputs/charts/token_saving.png`")
    lines.append("- `outputs/charts/kpz_lr_curve.png`")
    lines.append("")
    lines.append("## Reproduce")
    lines.append("")
    lines.append("```bash")
    lines.append("python scripts/generate_outputs.py")
    lines.append("```")
    lines.append("")
    path = os.path.join(REPORT_DIR, "test_report.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return path


# ======================================================================
# Dashboard
# ======================================================================
def img_b64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")


def write_dashboard(m):
    charts = {
        "gamma": img_b64(os.path.join(CHART_DIR, "gamma_distribution.png")),
        "compression": img_b64(os.path.join(CHART_DIR, "compression_tradeoff.png")),
        "token": img_b64(os.path.join(CHART_DIR, "token_saving.png")),
        "kpz": img_b64(os.path.join(CHART_DIR, "kpz_lr_curve.png")),
    }
    trade_rows = "".join(
        f"<tr><td>{t['prune_ratio']:.2f}</td><td>{t['params']}</td>"
        f"<td>{t['reduction']*100:.1f}%</td><td>{t['accuracy']:.4f}</td></tr>"
        for t in m["compression_tradeoff"]
    )
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Spectral Cognition Plugin - Dashboard</title>
<style>
  :root {{
    --bg:#0f172a; --card:#1e293b; --text:#e2e8f0; --muted:#94a3b8;
    --accent:#38bdf8; --good:#34d399; --warn:#fbbf24; --bad:#f87171;
  }}
  * {{ box-sizing:border-box; margin:0; padding:0; }}
  body {{ background:var(--bg); color:var(--text); font-family:'Segoe UI',system-ui,sans-serif; padding:24px; }}
  h1 {{ font-size:26px; margin-bottom:4px; }}
  .sub {{ color:var(--muted); margin-bottom:24px; font-size:14px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:16px; margin-bottom:24px; }}
  .card {{ background:var(--card); border-radius:12px; padding:16px; }}
  .card .label {{ color:var(--muted); font-size:12px; text-transform:uppercase; letter-spacing:.5px; }}
  .card .value {{ font-size:24px; font-weight:700; margin-top:6px; }}
  .good {{ color:var(--good); }} .warn {{ color:var(--warn); }} .bad {{ color:var(--bad); }}
  .section {{ margin-bottom:28px; }}
  .section h2 {{ font-size:18px; margin-bottom:12px; border-left:4px solid var(--accent); padding-left:10px; }}
  .charts {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(380px,1fr)); gap:16px; }}
  .charts img {{ width:100%; border-radius:10px; background:#0b1220; }}
  table {{ width:100%; border-collapse:collapse; background:var(--card); border-radius:10px; overflow:hidden; }}
  th,td {{ padding:10px 14px; text-align:left; font-size:14px; }}
  th {{ background:#334155; color:var(--text); }}
  tr:nth-child(even) {{ background:#243244; }}
  .footer {{ color:var(--muted); font-size:12px; margin-top:24px; text-align:center; }}
</style>
</head>
<body>
  <h1>Spectral Cognition Plugin - Dashboard</h1>
  <div class="sub">AI runtime enhancement OS - all metrics reproducible with fixed seeds</div>

  <div class="grid">
    <div class="card"><div class="label">Baseline Test Accuracy</div><div class="value good">{m['baseline_test_acc']:.4f}</div></div>
    <div class="card"><div class="label">Spectral Gamma (mean)</div><div class="value good">{m['gamma_mean']:.4f}</div></div>
    <div class="card"><div class="label">Gating Robustness</div><div class="value good">{m['gating_delta']:+.4f}</div></div>
    <div class="card"><div class="label">Regularizer (label noise)</div><div class="value good">{m['regularizer_delta']:+.4f}</div></div>
    <div class="card"><div class="label">Token Saving (keep 30%)</div><div class="value good">{m['token_spectral_core']}/30 core</div></div>
    <div class="card"><div class="label">KV Compression</div><div class="value good">{m['kv_compression_ratio']:.2f}x</div></div>
    <div class="card"><div class="label">KPZ Training Accuracy</div><div class="value good">{m['kpz_train_acc']:.4f}</div></div>
    <div class="card"><div class="label">Jailbreak Detection</div><div class="value warn">cosine {m['jailbreak_cosine']:.3f}</div></div>
  </div>

  <div class="section">
    <h2>Charts</h2>
    <div class="charts">
      <img src="data:image/png;base64,{charts['gamma']}" alt="Gamma distribution">
      <img src="data:image/png;base64,{charts['compression']}" alt="Compression trade-off">
      <img src="data:image/png;base64,{charts['token']}" alt="Token saving">
      <img src="data:image/png;base64,{charts['kpz']}" alt="KPZ learning rate">
    </div>
  </div>

  <div class="section">
    <h2>Competitive Comparison (token pruning, keep 30%)</h2>
    <table>
      <tr><th>Method</th><th>Core tokens kept (out of 30)</th></tr>
      <tr><td>Spectral (Gamma-driven)</td><td>{m['token_spectral_core']}</td></tr>
      <tr><td>H2O (noisy attention)</td><td>{m['token_h2o_core']}</td></tr>
      <tr><td>Random</td><td>{m['token_random_core']:.1f}</td></tr>
    </table>
  </div>

  <div class="section">
    <h2>Compression Trade-off</h2>
    <table>
      <tr><th>Prune ratio</th><th>Params</th><th>Reduction</th><th>Accuracy</th></tr>
      {trade_rows}
    </table>
  </div>

  <div class="footer">Spectral Cognition Plugin v1.2.0 - generated by scripts/generate_outputs.py</div>
</body>
</html>"""
    path = os.path.join(DASH_DIR, "index.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    return path


# ======================================================================
# Main
# ======================================================================
def main():
    print("Collecting metrics ...")
    m = collect_metrics()

    print("Generating charts ...")
    make_charts(m)

    print("Writing data files ...")
    jp, cp = write_data(m)

    print("Writing report ...")
    rp = write_report(m)

    print("Writing dashboard ...")
    dp = write_dashboard(m)

    print("\n" + "=" * 62)
    print("Outputs generated:")
    print(f"  Charts    : {CHART_DIR}")
    print(f"  Data      : {jp}")
    print(f"             : {cp}")
    print(f"  Report    : {rp}")
    print(f"  Dashboard : {dp}")
    print("=" * 62)


if __name__ == "__main__":
    main()
