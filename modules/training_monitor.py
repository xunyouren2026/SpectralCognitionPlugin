"""Geometry-aware training monitor (Gamma dashboard, side-channel only).

Samples per-layer Gamma during training and raises *recommendations*:
  - collapse alert : last-layer Gamma collapsing far below its moving average
                     (early crash signal, BEFORE the loss explodes)
  - economic depth : locates the "plateau -> drop" cliff in the Gamma-depth
                     curve (beyond this adding layers wastes compute)
  - module split   : compares averaged Gamma of attn-type vs mlp-type layers

ETHICS / BOUNDARY (same as the SKILL spec):
  Gamma is a METRIC, not an optimization target. This monitor NEVER touches
  gradients, loss, or weights. It only observes and reports; a human (or an
  outer orchestrator) decides on rollback / LR / width. Minimizing Gamma
  directly would destroy representation capacity.
"""
import json
import os


class TrainingMonitor:
    """Side-channel Gamma observer for a training loop.

    gamma_fn : zero-arg callable returning {layer_name: gamma} for the current
               weights, e.g. `lambda: gamma_report(model, make_input)`.
    """

    def __init__(self, gamma_fn, collapse_ratio=0.5, window=30,
                 economic_threshold=0.25):
        self.gamma_fn = gamma_fn
        self.collapse_ratio = collapse_ratio
        self.window = max(2, int(window))
        self.economic_threshold = economic_threshold
        self.history = []          # list of per-step dicts
        self._last_layer_ema = None

    # ------------------------------------------------------------------
    def sample(self, step):
        """Measure current Gamma, record it, and return (record, alerts)."""
        rep = self.gamma_fn()
        vals = list(rep.values())
        gmean = sum(vals) / len(vals) if vals else 0.0
        record = {"step": step, "per_layer": rep, "mean": gmean,
                  "n_layers": len(vals)}
        self.history.append(record)

        coll = self.collapse_alert(record)
        econ = self.economic_depth(record["per_layer"])
        return record, {"collapse": coll, "economic_depth": econ}

    # ------------------------------------------------------------------
    def collapse_alert(self, record=None):
        """True if the top-layer Gamma drops below ratio x EMA(last-layer)."""
        if not self.history:
            return {"alert": False, "reason": "no history"}
        rec = record or self.history[-1]
        # pick the deepest layer as the signal
        keys = sorted((k for k in rec["per_layer"]),
                      key=self._depth_key, reverse=True)
        if not keys:
            return {"alert": False, "reason": "no layers"}
        last_g = rec["per_layer"][keys[0]]
        window = self.history[-self.window:]
        ema = sum(h["per_layer"].get(keys[0], last_g) for h in window) / len(window)
        ratio = last_g / ema if ema > 1e-12 else 1.0
        self._last_layer_ema = ema
        return {"alert": ratio < self.collapse_ratio,
                "ratio": round(ratio, 3), "ema": round(ema, 3),
                "last_g": round(last_g, 3),
                "signal_layer": keys[0]}

    # ------------------------------------------------------------------
    def economic_depth(self, per_layer):
        """Find the plateau->drop cliff; return suggested depth (layers kept).

        Strategy: locate the steepest downward step after which Gamma stays
        below the plateau (heuristic, architecture-dependent).
        """
        if not per_layer:
            return {"cliff_layer": None, "opt_depth": None}
        ordered = sorted(per_layer.items(), key=lambda kv: self._depth_key(kv[0]))
        layers = [self._depth_key(k) for k, _ in ordered]
        values = [v for _, v in ordered]
        plateau = sum(values) / len(values) if values else 0.0
        # first index where value drops below (plateau * (1 - threshold)) or cliff
        cliff = None
        for i, v in enumerate(values):
            if v < plateau * (1 - self.economic_threshold):
                cliff = i
                break
        opt = layers[cliff - 1] if (cliff and cliff >= 1) else (layers[-1] if layers else None)
        return {"cliff_layer": layers[cliff] if cliff else None,
                "opt_depth": opt}

    # ------------------------------------------------------------------
    def module_split(self, attn_keys=("attn", "k_proj", "c_attn"),
                     mlp_keys=("mlp", "gate", "c_fc", "c_proj"),
                     recent=None):
        """Average Gamma of attn- vs mlp-type layers over the last `recent` steps."""
        regs = self.history if recent is None else self.history[-recent:]
        acc = {"attn": [], "mlp": []}
        for rec in regs:
            for name, g in rec["per_layer"].items():
                if any(k in name for k in attn_keys):
                    acc["attn"].append(g)
                elif any(k in name for k in mlp_keys):
                    acc["mlp"].append(g)
        out = {}
        for key, arr in acc.items():
            if arr:
                out[key] = {"mean": sum(arr) / len(arr),
                            "samples": len(arr),
                            "min": min(arr), "max": max(arr)}
        return out

    # ------------------------------------------------------------------
    def export(self, path=None):
        payload = {"collapse_ratio": self.collapse_ratio,
                   "window": self.window,
                   "steps": len(self.history),
                   "final_economic_depth": (self.economic_depth(self.history[-1]["per_layer"])
                                            if self.history else None),
                   "module_split": self.module_split(),
                   "history": self.history}
        if path:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2, ensure_ascii=False)
            return path
        return payload

    @staticmethod
    def _depth_key(name):
        """Best-effort numeric layer depth from names like h.3 / layers.7 / '0'."""
        import re
        m = re.search(r"(\d+)", name)
        return int(m.group(1)) if m else 1 << 30


def monitor_from_model(model, make_input, **kw):
    """Convenience: wrap a model + one-forward callable into a monitor.

    make_input : zero-arg callable running one forward pass (like gamma_report).
    """
    from .quick_gamma import gamma_report
    return TrainingMonitor(lambda: gamma_report(model, make_input), **kw)
