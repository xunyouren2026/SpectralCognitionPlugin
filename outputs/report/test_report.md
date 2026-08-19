# Spectral Cognition Plugin - Test Report

All metrics are reproducible with fixed seeds. No external data required.

## 1. Inference Enhancement

| Metric | Value |
|---|---|
| Baseline test accuracy | 0.9215 |
| Spectral Gamma (mean) | 0.9951 |
| Noisy accuracy (base -> gated) | 0.7877 -> 0.7923 |
| Gating delta | +0.0046 |
| Label-noise accuracy (base -> reg) | 0.6815 -> 0.7708 |
| Regularizer delta | +0.0892 |

## 2. Token Saving (keep 30%)

| Method | Core tokens kept (out of 30) |
|---|---|
| Spectral | 30 |
| H2O (noisy attention) | 25 |
| Random | 9.7 |

## 3. KV Cache

- Compression: 200 -> 110 tokens (1.82x)

## 4. Training + Compression

- KPZ learning rate: 1.114e-02 (N = 850 params)
- KPZ training accuracy: 1.0000

| Prune ratio | Params | Reduction | Accuracy |
|---|---|---|---|
| 0.30 | 796 | 6.4% | 1.0000 |
| 0.50 | 612 | 28.0% | 0.9950 |
| 0.70 | 340 | 60.0% | 0.9850 |
| 0.85 | 204 | 76.0% | 0.9900 |

## 5. AI Safety (Direction Matching) & SDRT

- Jailbreak direction cosine: 0.010 (rotation detected if < 0.7)
- SDRT output flip rate: 100.00%

## Charts

- `outputs/charts/gamma_distribution.png`
- `outputs/charts/compression_tradeoff.png`
- `outputs/charts/token_saving.png`
- `outputs/charts/kpz_lr_curve.png`

## Reproduce

```bash
python scripts/generate_outputs.py
```
