"""Validate 5 engineering-value claims of the Gamma depth-signature.

Claims (from user analysis):
  C1. Depth ruler  - Gamma saturates beyond some depth -> find optimal depth
  C2. Memory vs reasoning layers - shallow high-entropy, deep relatively cohesive
  C3. Cross-arch transfer - same-depth Gamma aligns across architectures
  C4. Width/sparsity - low Gamma signals redundancy -> pruning & quantization limits
  C5. Early-warning - Gamma drops before loss => detect collapse/overfit

Method: controlled synthetic MLP experiments (pure torch, CPU, seconds) so each
claim is tested against known ground truth, not an overclaimed extrapolation.

Usage: python validate_engineer_claims.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "spectral-cognition",
))

import torch
import torch.nn as nn

from modules import SpectralCognitionPlugin


def gamma_of(plugin, acts):
    gs = []
    for name, H in acts.items():
        E, G, _ = plugin.spls[name].analyze(H)
        if G > 1e-6 and G < 0.999:  # skip trivial low-dim layers
            gs.append(G)
    return sum(gs) / len(gs) if gs else 0.0


def build_mlp(width, depth, in_dim=32):
    seq = [nn.Linear(in_dim, width), nn.GELU()]
    for _ in range(depth - 1):
        seq += [nn.Linear(width, width), nn.GELU()]
    seq.append(nn.Linear(width, 8))
    return nn.Sequential(*seq)


def hidden_linears(model, depth):
    """Return the Linear modules feeding each hidden GELU (indices 0,2,...,2depth-2)."""
    return [model[i * 2] for i in range(depth)]  # Linear at even indices before GELU


def probe_mlp(model, n_batch=256, in_dim=32):
    torch.manual_seed(0)
    x = torch.randn(n_batch, in_dim)
    with torch.no_grad():
        model(x)
    return model


# ------------------------------------------------------------------ C1/C2 depth
def experiment_depth_saturation():
    """Gamma vs depth, fixed width. Expect: fast rise, then saturation."""
    results = []
    for depth in [2, 4, 8, 16, 32]:
        m = build_mlp(128, depth)
        plugin = SpectralCognitionPlugin(m, N_max=8, gate_strength=0.0)
        probe_mlp(m)
        results.append({"depth": depth, "gamma": gamma_of(plugin, plugin.activations)})
    print("\n[C1] Depth ruler (width=128): depth -> gamma")
    for r in results:
        print(f"  depth{r['depth']:>3}  gamma={r['gamma']:.4f}")
    return results


def experiment_width_invariance():
    """C4a: Gamma should be roughly width-invariant at fixed depth."""
    results = []
    for width in [32, 64, 128, 256]:
        m = build_mlp(width, 8)
        plugin = SpectralCognitionPlugin(m, N_max=8, gate_strength=0.0)
        probe_mlp(m)
        results.append({"width": width, "gamma": gamma_of(plugin, plugin.activations)})
    print("\n[C4a] Width invariance (depth=8): width -> gamma")
    for r in results:
        print(f"  width{r['width']:>4}  gamma={r['gamma']:.4f}")
    return results


def experiment_pruning_redundancy():
    """C4b: Zeroing a layer's output changes Gamma iff that layer is not redundant."""
    torch.manual_seed(1)
    m = build_mlp(256, 8)
    plugin = SpectralCognitionPlugin(m, N_max=8, gate_strength=0.0)
    probe_mlp(m)
    g_baseline = gamma_of(plugin, plugin.activations)
    print(f"\n[C4b] Pruning redundancy: baseline gamma={g_baseline:.4f}")

    # prune (zero) each hidden layer, measure Gamma shift vs baseline
    shifts = []
    for i, layer in enumerate(hidden_linears(m, 8)):
        weight = layer.weight.data.clone()
        layer.weight.data.zero_()
        plugin.activations.clear()
        probe_mlp(m)
        g_after = gamma_of(plugin, plugin.activations)
        layer.weight.data.copy_(weight)  # restore
        shifts.append({"pruned_layer": i, "gamma_before": g_baseline,
                       "gamma_after": g_after, "delta": g_after - g_baseline})
    for s in shifts:
        print(f"  prune L{s['pruned_layer']}: delta={s['delta']:+.4f}")
    return shifts


def experiment_collapse_warning():
    """C5: Early-warning - does Gamma collapse before loss explodes?
    Force a hidden layer to collapse (constant output) -> Gamma should tank."""
    torch.manual_seed(2)
    m = build_mlp(128, 6)
    plugin = SpectralCognitionPlugin(m, N_max=8, gate_strength=0.0)
    x = torch.randn(256, 32)

    # healthy
    with torch.no_grad():
        m(x)
    g_healthy = gamma_of(plugin, plugin.activations)

    # collapse layer 3: make its output constant (representational collapse)
    with torch.no_grad():
        layer = hidden_linears(m, 6)[3]  # the Linear before hidden GELU #3
        # zero weights, constant bias -> representative collapse
        layer.bias.data.fill_(0.0)
        layer.weight.data.zero_()
        layer.bias.data[0] = 1.0
        m(x)
    g_collapsed = gamma_of(plugin, plugin.activations)
    print(f"\n[C5] Early-warning: healthy gamma={g_healthy:.4f} -> "
          f"collapsed gamma={g_collapsed:.4f} (delta={g_collapsed-g_healthy:+.4f})")
    return {"healthy": g_healthy, "collapsed": g_collapsed}


def experiment_depth_gradient_real():
    """C2: Real Qwen per-layer data - shallow vs deep mean Gamma."""
    p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "spectral-cognition", "outputs", "data", "perlayer_gamma.json")
    import re
    with open(p) as f:
        d = json.load(f)
    # mean gamma per layer index (attention attn proj excluded to isolate MLP)
    per_layer = {}
    for e in d:
        m = re.search(r'layers\.(\d+)\.(self_attn|mlp)\.([a-z_]+)', e["layer"])
        if not m or m.group(2) == "self_attn":
            continue
        idx = int(m.group(1))
        per_layer.setdefault(idx, []).append(e["gamma"])
    depth_gamma = {i: sum(vs)/len(vs) for i, vs in per_layer.items()}
    shallow = sum(depth_gamma[i] for i in range(0, 6)) / 6
    deep = sum(depth_gamma[i] for i in range(18, 24)) / 6
    print(f"\n[C2] Real Qwen MLP gamma - shallow(L0-5)={shallow:.4f} deep(L18-23)={deep:.4f} delta={deep-shallow:+.4f}")
    return {"shallow": shallow, "deep": deep}


if __name__ == "__main__":
    report = {
        "c1_depth_saturation": experiment_depth_saturation(),
        "c4a_width_invariance": experiment_width_invariance(),
        "c4b_pruning_redundancy": experiment_pruning_redundancy(),
        "c5_collapse_warning": experiment_collapse_warning(),
        "c2_real_depth_gradient": experiment_depth_gradient_real(),
    }
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "spectral-cognition", "outputs", "data",
                       "results_engineer_claims.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved -> {out}")