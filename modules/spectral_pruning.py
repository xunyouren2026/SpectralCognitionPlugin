"""
谱剪枝（Spectral Pruning / SVD 无损压缩）
==========================================
基于随机矩阵理论：训练好的权重矩阵的奇异值谱可分解为
  - Wigner 核心（小奇异值）：服从半圆律，代表随机噪声/泛化基石
  - Gamma 尾部（大奇异值）：服从 Gamma 分布，对应过拟合信号

提供三种操作：
  1. spectral_rank_analysis : 分析各层奇异值谱，报告能量集中度与压缩潜力
  2. spectral_prune          : 置零小奇异值（保留 top-k 大奇异值，标准低秩近似）
  3. spectral_compress       : 低秩因子化（真正减少参数量，替换为 LowRankLinear）
  4. finetune                : 剪枝后微调恢复精度（可选）

对任意 nn.Linear 层（含 bias）有效，不破坏模型结构语义。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LowRankLinear(nn.Module):
    """低秩线性层：W ≈ A @ B，A:(out, k)，B:(k, in)。

    前向用两步线性变换 y = (x @ B^T) @ A^T，避免重构完整矩阵。
    参数量 = out*k + k*in（远小于 out*in 当 k 较小时）。
    """

    def __init__(self, in_features, out_features, rank, bias=None):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = max(1, int(rank))
        self.A = nn.Parameter(torch.empty(out_features, self.rank))
        self.B = nn.Parameter(torch.empty(self.rank, in_features))
        if bias is not None:
            self.bias = nn.Parameter(bias)
        else:
            self.register_parameter("bias", None)
        nn.init.kaiming_uniform_(self.A, a=5 ** 0.5)
        nn.init.kaiming_uniform_(self.B, a=5 ** 0.5)

    def forward(self, x):
        h = F.linear(x, self.B)          # (..., k)
        return F.linear(h, self.A, self.bias)  # (..., out)

    def extra_repr(self):
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"rank={self.rank}"
        )


def _iter_linear(model):
    """遍历模型中的 nn.Linear 层（含嵌套）。"""
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            yield name, module


def spectral_rank_analysis(model: nn.Module):
    """分析各线性层的奇异值谱，报告能量集中度与压缩潜力。

    返回
    ----
    list[dict] : 每层一条，含 name/shape/奇异值/前3大能量占比/有效秩/压缩潜力
    """
    results = []
    for name, module in _iter_linear(model):
        W = module.weight.data.float()
        S = torch.linalg.svdvals(W)
        total = S.sum().clamp(min=1e-12)
        top3_energy = float(S[:3].sum() / total)
        cum = torch.cumsum(S, 0) / total
        eff_rank = int((cum >= 0.9).nonzero()[0].item()) + 1
        results.append(
            {
                "name": name,
                "shape": tuple(W.shape),
                "singular_values": S,
                "top3_energy": top3_energy,
                "effective_rank_90": eff_rank,
                "compression_potential": 1.0
                - eff_rank / max(min(W.shape), 1),
            }
        )
    return results


def spectral_prune(model: nn.Module, prune_ratio: float = 0.7):
    """置零小奇异值（保留 top-k 大奇异值）。

    参数
    ----
    model : nn.Module
        目标模型。
    prune_ratio : float
        剪枝比例（置零的奇异值占比），通常 0.7。

    返回
    ----
    (model, stats) : 剪枝后的模型与逐层统计。
    """
    stats = []
    for name, module in _iter_linear(model):
        W = module.weight.data
        U, S, Vt = torch.linalg.svd(W, full_matrices=False)
        k = max(1, int(S.numel() * (1.0 - prune_ratio)))
        S_new = torch.zeros_like(S)
        S_new[:k] = S[:k]
        module.weight.data = (U @ torch.diag(S_new) @ Vt).to(W.dtype)
        stats.append(
            {
                "name": name,
                "rank_kept": k,
                "rank_total": int(S.numel()),
                "energy_kept": float(S[:k].sum() / S.sum().clamp(min=1e-12)),
            }
        )
    return model, stats


def spectral_compress(model: nn.Module, prune_ratio: float = 0.7):
    """低秩因子化压缩：将 nn.Linear 替换为 LowRankLinear，真正减少参数量。

    参数
    ----
    model : nn.Module
        目标模型。
    prune_ratio : float
        剪枝比例（丢弃的奇异值占比），通常 0.7。

    返回
    ----
    (model, stats) : 压缩后的模型与逐层统计（含实际压缩率）。
    """
    stats = []
    for name, module in list(_iter_linear(model)):
        W = module.weight.data
        U, S, Vt = torch.linalg.svd(W, full_matrices=False)
        k = max(1, int(S.numel() * (1.0 - prune_ratio)))
        A = (U[:, :k] @ torch.diag(S[:k])).to(W.dtype)  # (out, k)
        B = Vt[:k, :].to(W.dtype)                        # (k, in)
        bias = module.bias.data if module.bias is not None else None

        lr = LowRankLinear(module.in_features, module.out_features, k, bias)
        lr.A.data = A
        lr.B.data = B

        # 替换模块（处理嵌套路径）
        parent = model
        parts = name.split(".")
        for p in parts[:-1]:
            parent = getattr(parent, p)
        setattr(parent, parts[-1], lr)

        orig = module.weight.numel() + (
            module.bias.numel() if module.bias is not None else 0
        )
        new = A.numel() + B.numel() + (bias.numel() if bias is not None else 0)
        stats.append(
            {
                "name": name,
                "rank": k,
                "orig_params": orig,
                "new_params": new,
                "compression_ratio": orig / max(new, 1),
                "energy_kept": float(S[:k].sum() / S.sum().clamp(min=1e-12)),
            }
        )
    return model, stats


def finetune(
    model: nn.Module,
    batches,
    steps: int = 5,
    lr: float = 1e-5,
    criterion=None,
):
    """剪枝后微调恢复精度（可选）。

    参数
    ----
    model : nn.Module
        剪枝后的模型。
    batches : iterable
        可迭代的 (x, y) 批次。
    steps : int
        微调步数（5~10 通常足够）。
    lr : float
        微调学习率（宜小，如 1e-5）。
    criterion : callable | None
        损失函数，默认 CrossEntropyLoss。

    返回
    ----
    model : nn.Module
        微调后的模型。
    """
    if criterion is None:
        criterion = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    count = 0
    for x, y in batches:
        if count >= steps:
            break
        opt.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        opt.step()
        count += 1
    return model
