"""
训练 + 压缩全链路演示
======================
展示 KPZ 调度器 + 谱剪枝的组合效果：
  1. 用 KPZ 调度器训练模型（零调参自动学习率）
  2. 谱分析奇异值谱（Wigner 核心 vs Gamma 尾部）
  3. 谱剪枝（低秩压缩），展示压缩率-精度权衡
  4. 对比压缩前后精度与参数量

运行：python scripts/training_compression_demo.py
"""

import copy
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F

from modules import (
    KPZScheduler,
    count_parameters,
    spectral_rank_analysis,
    spectral_compress,
    finetune,
)


class MLP(nn.Module):
    """带瓶颈结构的残差 MLP（模拟真实模型，权重天然低秩）。

    每个残差块：64 -> 8 -> 64（瓶颈），瓶颈层权重秩 <= 8，
    因此谱剪枝能高效压缩且精度几乎不降（对应论文 SH-GNN 场景）。
    """

    def __init__(self, d_in=8, d_hidden=64, bottleneck=8, n_layers=3, n_classes=2):
        super().__init__()
        self.input = nn.Linear(d_in, d_hidden)
        self.blocks = nn.ModuleList()
        for _ in range(n_layers):
            self.blocks.append(
                nn.Sequential(
                    nn.Linear(d_hidden, bottleneck),  # 下投影（低秩）
                    nn.GELU(),
                    nn.Linear(bottleneck, d_hidden),  # 上投影（低秩）
                )
            )
        self.head = nn.Linear(d_hidden, n_classes)

    def forward(self, x):
        h = F.gelu(self.input(x))
        for b in self.blocks:
            h = h + b(h)
        return self.head(h)


def make_data(n=2000, d=64, seed=0):
    torch.manual_seed(seed)
    X = torch.randn(n, d)
    # 低维信号：决策只依赖前 3 维（其余 61 维是无关噪声）。
    # 模型被迫学习低秩权重 -> 谱剪枝能高效压缩且精度几乎不降。
    y = ((X[:, 0] + X[:, 1] + 0.3 * X[:, 2] ** 2) > 0).long()
    return X, y


def accuracy(model, X, y):
    model.eval()
    with torch.no_grad():
        pred = model(X).argmax(1)
    return (pred == y).float().mean().item()


def main():
    print("=" * 62)
    print("训练 + 压缩全链路演示（KPZ 调度器 + 谱剪枝）")
    print("=" * 62)

    X, y = make_data()
    # 小训练集（500）制造过拟合，大测试集评估泛化
    X_train, y_train = X[:500], y[:500]
    X_test, y_test = X[500:], y[500:]

    # ------------------------------------------------------------------
    # 1. KPZ 调度器训练
    # ------------------------------------------------------------------
    print("\n[1] KPZ 调度器训练（零调参自动学习率）...")
    model = MLP(d_in=64)
    N = count_parameters(model)
    # base_lr 是 KPZ 标度律的"参考值"（N=1 时的学习率），
    # 实际学习率 = base_lr * N^(-2/3)。对 N≈25k 的模型取 base_lr=1.0
    # 得到实际 LR ≈ 1.15e-3（Adam 的合理量级）。
    base_lr = 1.0
    opt = torch.optim.Adam(model.parameters(), lr=base_lr)
    sched = KPZScheduler(opt, model, base_lr=base_lr, warmup_steps=50)
    loss_fn = nn.CrossEntropyLoss()

    print(f"    参数量 N = {N}")
    print(f"    KPZ 学习率 = {sched.get_kpz_lr():.3e} "
          f"(= {base_lr} * {N}^(-2/3))")

    for epoch in range(300):
        model.train()
        opt.zero_grad()
        out = model(X_train)
        loss = loss_fn(out, y_train)
        loss.backward()
        opt.step()
        sched.step()
        if epoch % 75 == 0:
            acc = accuracy(model, X_train, y_train)
            lr = opt.param_groups[0]["lr"]
            print(f"    epoch {epoch:3d}: loss={loss.item():.4f} "
                  f"train_acc={acc:.4f} lr={lr:.3e}")

    acc_train = accuracy(model, X_train, y_train)
    acc_test = accuracy(model, X_test, y_test)
    print(f"    训练完成: train_acc={acc_train:.4f} test_acc={acc_test:.4f} "
          f"(过拟合 {acc_train - acc_test:+.4f})")

    # ------------------------------------------------------------------
    # 2. 谱分析（奇异值谱）
    # ------------------------------------------------------------------
    print("\n[2] 谱分析（奇异值谱：Wigner 核心 vs Gamma 尾部）...")
    analysis = spectral_rank_analysis(model)
    for a in analysis:
        print(f"    层 {a['name']}: 形状{a['shape']} "
              f"前3大奇异值能量={a['top3_energy']:.3f} "
              f"有效秩(90%)={a['effective_rank_90']} "
              f"压缩潜力={a['compression_potential']:.2f}")

    # ------------------------------------------------------------------
    # 3. 谱剪枝（低秩压缩，展示权衡）
    # ------------------------------------------------------------------
    print("\n[3] 谱剪枝（低秩压缩）...")
    print(f"    {'prune_ratio':>11} {'参数':>8} {'减少':>8} "
          f"{'test_acc':>9} {'相对':>8}")
    results = []
    for ratio in [0.3, 0.5, 0.7, 0.85]:
        model_c = copy.deepcopy(model)  # 每次用原始模型的副本
        model_c, cstats = spectral_compress(model_c, prune_ratio=ratio)
        new_params = count_parameters(model_c)
        acc_c = accuracy(model_c, X_test, y_test)
        results.append((ratio, new_params, acc_c))
        print(f"    {ratio:>11.2f} {new_params:>8} "
              f"{1 - new_params/N:>7.1%} {acc_c:>9.4f} "
              f"{acc_c - acc_test:>+8.4f}")

    # 微调恢复（用 0.7 演示）
    model_c = copy.deepcopy(model)
    model_c, _ = spectral_compress(model_c, prune_ratio=0.7)
    new_params = count_parameters(model_c)
    acc_c = accuracy(model_c, X_test, y_test)
    batches = [(X_train, y_train)] * 5
    model_c = finetune(model_c, batches, steps=5, lr=1e-4)
    acc_ft = accuracy(model_c, X_test, y_test)
    print(f"    微调 5 步后 (prune_ratio=0.7): test_acc={acc_ft:.4f} "
          f"(相对压缩前 {acc_ft - acc_test:+.4f})")

    # ------------------------------------------------------------------
    # 汇总
    # ------------------------------------------------------------------
    print("\n" + "=" * 62)
    print("全链路汇总")
    print(f"  KPZ 调度器: 零调参自动学习率 {sched.get_kpz_lr():.3e}")
    print(f"  谱剪枝(0.7): 参数 {N} -> {new_params}（减少 {1 - new_params/N:.1%}）")
    print(f"  精度: 训练前 {acc_test:.4f} -> 压缩后 {acc_c:.4f} "
          f"-> 微调后 {acc_ft:.4f}")
    print("=" * 62)


if __name__ == "__main__":
    main()
