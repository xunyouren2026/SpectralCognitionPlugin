"""
节省 Token 模块端到端演示
==========================
证明：谱重要性剪枝在节省 token 的同时保持模型精度。

场景：序列分类任务。每个序列 = 20 个"核心"token（携带类别信号）
+ 80 个"噪声"token（随机）。训练一个小模型基于核心 token 分类。
推理时把序列压缩到 30% token，对比：
  - 谱剪枝（保留谱重要性最高的 token）
  - 随机剪枝（随机保留）

预期：谱剪枝保留核心 token -> 精度几乎不降；随机剪枝丢失核心
token -> 精度大幅下降。

运行：python scripts/token_saver_demo.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F

from modules import SpectralTokenPruner


# ----------------------------------------------------------------------
# 数据：序列分类（核心 token 携带类别信号 + 噪声 token）
# ----------------------------------------------------------------------
def make_sequences(n=400, n_core=5, n_noise=95, d=64, seed=0):
    """生成序列：前 n_core 个是核心 token（双簇，强信号），后 n_noise 个是噪声。"""
    torch.manual_seed(seed)
    X = []
    y = []
    for _ in range(n):
        cls = torch.randint(0, 2, (1,)).item()
        center = torch.tensor([5.0] * d) if cls == 0 else torch.tensor([-5.0] * d)
        core = center + 0.5 * torch.randn(n_core, d)
        noise = 3.0 * torch.randn(n_noise, d)
        seq = torch.cat([core, noise], dim=0)  # (n_core+n_noise, d)
        X.append(seq)
        y.append(cls)
    return torch.stack(X), torch.tensor(y)


class SeqClassifier(nn.Module):
    """基于 token 均值池化的序列分类器。"""

    def __init__(self, d=64, h=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, 2)
        )

    def forward(self, seq):
        # seq: (B, S, d) -> 均值池化 -> (B, d)
        h = seq.mean(dim=1)
        return self.net(h)


def train(model, X, y, epochs=300, lr=5e-3):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        out = model(X)
        loss = loss_fn(out, y)
        loss.backward()
        opt.step()


def accuracy(model, X, y):
    model.eval()
    with torch.no_grad():
        pred = model(X).argmax(dim=1)
    return (pred == y).float().mean().item()


def main():
    print("=" * 62)
    print("节省 Token 模块演示（谱剪枝 vs 随机剪枝）")
    print("=" * 62)

    X, y = make_sequences()
    perm = torch.randperm(len(X))
    X, y = X[perm], y[perm]
    X_train, y_train = X[:300], y[:300]
    X_test, y_test = X[300:], y[300:]

    # 训练基线
    model = SeqClassifier()
    train(model, X_train, y_train)
    acc_full = accuracy(model, X_test, y_test)
    print(f"\n[1] 基线（全序列 {X.shape[1]} token）: 测试准确率 {acc_full:.4f}")

    # 推理时剪枝到 30%
    keep_ratio = 0.3
    pruner = SpectralTokenPruner(keep_ratio=keep_ratio)

    def eval_pruned(prune_fn, tag):
        accs = []
        kept = []
        model.eval()
        with torch.no_grad():
            for i in range(len(X_test)):
                seq = X_test[i]  # (S, d)
                keep_idx = prune_fn(seq)
                seq_p = seq[keep_idx]
                kept.append(len(keep_idx))
                out = model(seq_p.unsqueeze(0))
                pred = out.argmax(dim=1).item()
                accs.append(pred == y_test[i].item())
        acc = sum(accs) / len(accs)
        print(f"    {tag}: 平均保留 {sum(kept)/len(kept):.0f} token "
              f"({sum(kept)/len(kept)/X.shape[1]*100:.0f}%), "
              f"测试准确率 {acc:.4f}")
        return acc

    print(f"\n[2] 推理时剪枝到 {keep_ratio*100:.0f}% token...")

    # 谱剪枝
    def spectral_prune(seq):
        keep_idx, _, _ = pruner.prune(seq)
        return keep_idx

    acc_spec = eval_pruned(spectral_prune, "谱剪枝")

    # 随机剪枝（多次平均）
    torch.manual_seed(0)
    acc_rand = 0.0
    n_trials = 5
    for t in range(n_trials):
        def random_prune(seq):
            k = max(1, int(round(keep_ratio * len(seq))))
            idx = torch.randperm(len(seq))[:k].sort()[0]
            return idx
        acc_rand += eval_pruned(random_prune, f"随机剪枝(trial {t+1})")
    acc_rand /= n_trials

    print(f"\n[3] 汇总")
    print(f"    全序列准确率: {acc_full:.4f}")
    print(f"    谱剪枝准确率: {acc_spec:.4f}（相对全序列 {acc_spec - acc_full:+.4f}）")
    print(f"    随机剪枝准确率: {acc_rand:.4f}（相对全序列 {acc_rand - acc_full:+.4f}）")
    print(f"    谱剪枝 vs 随机剪枝: {acc_spec - acc_rand:+.4f}")
    print(f"    token 节省: {1 - keep_ratio:.0%}")


if __name__ == "__main__":
    main()
