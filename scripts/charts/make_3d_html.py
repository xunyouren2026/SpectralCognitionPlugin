#!/usr/bin/env python3
"""Interactive (plotly) 3D visualizations from real test data.

Outputs : outputs/charts_3d/*_3d.html  (drag / zoom / hover values)
Usage   : python scripts/charts/make_3d_html.py
"""
import json, os, re
import numpy as np
import plotly.graph_objects as go

BASE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "outputs")
DATA = os.path.join(BASE, "data")
OUT = os.path.join(BASE, "charts_3d")
os.makedirs(OUT, exist_ok=True)

def write(fig, name):
    path = os.path.join(OUT, name)
    fig.write_html(path, include_plotlyjs=True)
    print("  ->", path)

# ---------------------------------------------------------------- 1. Terrain
perlayer = json.load(open(os.path.join(DATA, "perlayer_gamma.json"), encoding="utf-8"))
locs = {}
for it in perlayer:
    m = re.search(r"layers\.(\d+)\.(.+)", it["layer"])
    locs.setdefault(m.group(2), {})[int(m.group(1))] = it["gamma"]
subs = ["self_attn.k_proj","self_attn.v_proj","self_attn.o_proj","self_attn.q_proj",
        "mlp.down_proj","mlp.gate_proj","mlp.up_proj"]
labels = [("attn/" + s.split(".")[-1].replace("_proj","")) if "attn" in s
          else ("mlp/" + s.split(".")[-1].replace("_proj","")) for s in subs]
layers = sorted({l for d in locs.values() for l in d})
Z = np.array([[locs[s].get(l, 0.0) for l in layers] for s in subs])
fig = go.Figure(data=[
    go.Surface(x=layers, y=np.arange(len(subs)), z=Z, colorscale="Viridis",
               colorbar=dict(title="Gamma"), hovertemplate="layer=%{x}<br>%{y}<extra></extra>")
])
fig.update_layout(
    title="Qwen2.5-0.5B: Gamma spectral terrain (layer x sub-projection)",
    scene=dict(xaxis_title="Layer depth", yaxis_title="Sub-projection",
               yaxis=dict(tickvals=list(range(len(subs))), ticktext=labels),
               zaxis_title="Gamma"),
    width=980, height=680, margin=dict(l=0, r=0, t=50, b=0))
write(fig, "qwen_gamma_terrain_3d.html")

# ---------------------------------------------------------------- 2. LN funnel
abl = json.load(open(os.path.join(DATA, "results_ablation.json"), encoding="utf-8"))
ln = abl["ln_boundary"]
blocks = [b["block"] for b in ln]
stages = ["block input", "after LN", "block output"]
Z2 = np.column_stack([[b["in"] for b in ln], [b["ln"] for b in ln], [b["out"] for b in ln]])
fig = go.Figure(data=[
    go.Surface(x=blocks, y=np.arange(3), z=Z2, colorscale="Plasma",
               colorbar=dict(title="Gamma"))
])
fig.update_layout(
    title="Deep stacking: Gamma rebuilt across LayerNorm (funnel)",
    scene=dict(xaxis_title="MLP block", yaxis_title="Stage",
               yaxis=dict(tickvals=[0,1,2], ticktext=stages), zaxis_title="Gamma"),
    width=980, height=680, margin=dict(l=0, r=0, t=50, b=0))
write(fig, "stacking_ln_funnel_3d.html")

# ---------------------------------------------------------------- 3. Cross-arch bars
arch = json.load(open(os.path.join(DATA, "results_cross_arch.json"), encoding="utf-8"))
res = arch["results"]
names = [r["model"].split(" ")[0] for r in res]
gamma = [r["gamma_mean"] for r in res]
depth = [r.get("layers", 24) for r in res]
colors = ["#2e86de", "#e67e22", "#27ae60", "#c0392b"]
fig = go.Figure(data=[
    go.Scatter3d(x=names, y=depth, z=gamma, mode="markers+text",
                 text=[f"{g:.3f}" for g in gamma], textposition="top center",
                 marker=dict(size=32, color=colors, opacity=0.9),
                 hovertemplate="%{x}<br>layers=%{y}<br>Gamma=%{z:.3f}<extra></extra>")
])
fig.update_layout(
    title="Cross-architecture mean Gamma (scale & attention independent)",
    scene=dict(xaxis_title="Model", yaxis_title="Layers (depth)", zaxis_title="Gamma mean"),
    width=980, height=680, margin=dict(l=0, r=0, t=50, b=0))
write(fig, "cross_arch_gamma_3d.html")

print("Interactive HTML written to:", OUT)
