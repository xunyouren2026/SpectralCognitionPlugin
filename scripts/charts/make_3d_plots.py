#!/usr/bin/env python3
"""Generate 3D visualizations from real test data (English labels).

Inputs  : outputs/data/*.json (real measurements)
Outputs : outputs/charts_3d/*.png
Usage   : python scripts/charts/make_3d_plots.py
"""
import json, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

BASE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "outputs")
DATA = os.path.join(BASE, "data")
OUT = os.path.join(BASE, "charts_3d")
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- Plot 1
# Qwen2.5-0.5B: per-layer x sub-projection Gamma terrain
perlayer = json.load(open(os.path.join(DATA, "perlayer_gamma.json"), encoding="utf-8"))
locs = {}
for item in perlayer:
    m = re.search(r"layers\.(\d+)\.(.+)", item["layer"])
    layer = int(m.group(1)); sub = m.group(2)
    locs.setdefault(sub, {})[layer] = item["gamma"]
subs = ["self_attn.k_proj","self_attn.v_proj","self_attn.o_proj","self_attn.q_proj",
        "mlp.down_proj","mlp.gate_proj","mlp.up_proj"]
sublabels = {s: s.split("_")[2] if "attn" in s else "mlp."+s.split(".")[1].split("_")[0]
             for s in subs}
sublabels = {s: ("attn/"+s.split(".")[-1].replace("_proj","")) if "attn" in s
             else ("mlp/"+s.split(".")[-1].replace("_proj","")) for s in subs}
layers = sorted({l for d in locs.values() for l in d})
Xg, Yg = np.meshgrid(np.arange(len(layers)), np.arange(len(subs)))
Zg = np.array([[locs[s].get(l, 0.0) for l in layers] for s in subs])

fig = plt.figure(figsize=(12, 7.5))
ax = fig.add_subplot(111, projection="3d")
surf = ax.plot_surface(Xg, Yg, Zg, cmap="viridis", edgecolor="none", alpha=.95, linewidth=0)
ax.set_xlabel("Layer depth (0-23)")
ax.set_ylabel("Sub-projection")
ax.set_zlabel("Gamma")
ax.set_yticks(range(len(subs)))
ax.set_yticklabels([sublabels[s] for s in subs])
ax.view_init(elev=30, azim=-60)
ax.set_title("Qwen2.5-0.5B: Gamma spectral terrain (layer x sub-projection)")
fig.colorbar(surf, shrink=.6, aspect=14, label="Gamma (C-subspace energy)")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "qwen_gamma_terrain_3d.png"), dpi=160)
plt.close(fig)

# ---------------------------------------------------------------- Plot 2
# Deep-stacking LN-boundary funnel (block x stage -> Gamma)
abl = json.load(open(os.path.join(DATA, "results_ablation.json"), encoding="utf-8"))
ln = abl["ln_boundary"]
blocks = [b["block"] for b in ln]
stages = ["block input", "after LN", "block output"]
Z = np.column_stack([[b["in"] for b in ln], [b["ln"] for b in ln], [b["out"] for b in ln]])
X, Y = np.meshgrid(np.arange(len(blocks)), np.arange(3))
fig = plt.figure(figsize=(12, 7.5))
ax = fig.add_subplot(111, projection="3d")
surf = ax.plot_surface(X, Y, Z.T, cmap="plasma", edgecolor="none", linewidth=0)
ax.set_xlabel("MLP block (0-11)")
ax.set_ylabel("Stage within block")
ax.set_zlabel("Gamma")
ax.set_yticks([0, 1, 2])
ax.set_yticklabels(stages)
ax.view_init(elev=25, azim=-55)
ax.set_title("Deep stacking: Gamma rebuilt across LayerNorm (funnel)")
fig.colorbar(surf, shrink=.6, aspect=14, label="Gamma")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "stacking_ln_funnel_3d.png"), dpi=160)
plt.close(fig)

# ---------------------------------------------------------------- Plot 3
# Cross-architecture mean Gamma 3D bars (x depth, y arch, z Gamma)
arch = json.load(open(os.path.join(DATA, "results_cross_arch.json"), encoding="utf-8"))
res = arch["results"]
names = [r["model"] for r in res]
gammas = [r["gamma_mean"] for r in res]
depth = [r.get("layers", 24) for r in res]  # GPT-2 entry lacks layers; default 24
fig = plt.figure(figsize=(12, 7.5))
ax = fig.add_subplot(111, projection="3d")
colors = ["#2e86de", "#e67e22", "#27ae60", "#c0392b"]
xpos = np.arange(len(names)); dx = dy = 0.5
ax.bar3d(xpos, depth, np.zeros_like(xpos), dx, dy, gammas, color=colors, shade=True)
ax.set_xticks(xpos)
ax.set_xticklabels([n.split(" ")[0] for n in names], rotation=30, ha="right")
ax.set_xlabel("Model")
ax.set_ylabel("Layers (depth)")
ax.set_zlabel("Gamma mean")
ax.view_init(elev=25, azim=-65)
ax.set_title("Cross-architecture mean Gamma (scale & attention independent)")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "cross_arch_gamma_3d.png"), dpi=160)
plt.close(fig)

print("3D plots written to:", OUT)
