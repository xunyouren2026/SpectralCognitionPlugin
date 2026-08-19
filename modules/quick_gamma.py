"""Quick Gamma: PCA-based energy concentration (lightweight SPL proxy).

Gamma = fraction of squared singular values in the leading PCA axes of
centered activations. Unlike the full Gegenbauer SPL (modules/spectral_analysis)
which projects onto the l<=2 C-subspace of S^{d-1}, this is a cheap O(n d^2)
estimator. Use it for fast self-checks / engineering; use SPL for rigorous
cross-architecture claims. The two are NOT numerically interchangeable.
"""
import torch


def compute_gamma_pca(H, top_k=3, center=True, eps=1e-8):
    """Gamma ~ share of squared singular values in the top-k PCA axes.

    H      : (n, d) float tensor, rows = tokens / samples
    top_k  : number of leading axes to accumulate (C-subspace ~ 3 dims)
    eps    : regularization to avoid 0/0
    Returns float gamma in [0, 1].
    """
    H = torch.as_tensor(H, dtype=torch.float32)
    if H.dim() == 1:
        H = H.reshape(-1, 1)
    if H.dim() > 2:
        H = H.reshape(-1, H.shape[-1])
    n, d = H.shape
    if min(n, d) < top_k:           # too few samples/dims -> trivial saturation
        return 1.0
    if center:
        H = H - H.mean(dim=0, keepdim=True)
    with torch.no_grad():
        _, S, _ = torch.linalg.svd(H, full_matrices=False)
        E = (S * S).clamp_min(0.0)  # energy = squared singular values
    total = E.sum()
    return float(E[:top_k].sum() / (total + eps))


def register_gamma_hooks(model, top_k=3):
    """Attach forward hooks on every linear/conv layer; collect activations.

    Returns (hooks, get_gamma). Call model(...) then get_gamma() -> {name, gamma}.
    """
    acts = {}
    hooks = []

    def make(name):
        def hook(mod, inp, out):
            H = out[0] if isinstance(out, tuple) else out
            if H.dim() > 2:
                H = H.reshape(-1, H.shape[-1])
            if H.shape[-1] >= 3 and H.numel() < 100_000_000:
                acts[name] = H.detach().float()
        return hook

    for name, mod in model.named_modules():
        typ = type(mod).__name__
        if not (("Linear" in typ) or ("Conv" in typ)):
            continue
        try:
            d = next(mod.parameters()).shape[-1]
        except StopIteration:
            continue
        if d < 3:
            continue
        hooks.append(mod.register_forward_hook(make(name)))

    def get_gamma():
        return {name: compute_gamma_pca(H, top_k) for name, H in acts.items()}

    return hooks, get_gamma


def gamma_report(model, make_input, top_k=3):
    """One-shot per-layer Gamma report.

    make_input: zero-arg callable that runs one forward pass, e.g.
        lambda: model(input_ids)
    Returns {layer_name: gamma}.
    """
    hooks, get_gamma = register_gamma_hooks(model, top_k)
    try:
        with torch.no_grad():
            make_input()
    finally:
        for h in hooks:
            h.remove()
    return get_gamma()
