"""
KPZ 学习率调度器（Kardar-Parisi-Zhang Scheduler）
==================================================
基于 KPZ 普适类理论：SGD 的最优学习率与模型参数量 N 之间存在标度律

    eta_t = eta_base * N^(-2/3)

只需知道参数量 N，即可自动计算最优学习率量级，无需网格搜索调参。
与架构无关（CNN/Transformer/GNN/等变网络均可）。

完整调度（带线性 warmup）：
    eta_t = eta_kpz * (t / W),   0 <= t < W
    eta_t = eta_kpz,             t >= W
其中 eta_kpz = eta_base * N^(-2/3)，W 为 warmup 步数（通常取总步数 1%~2%）。

注：原论文公式中 warmup 阶段写为 eta_base * (t/W)，会在 t=W 处产生
不连续跳变（从 eta_base 骤降到 eta_kpz）。本实现将 warmup 目标修正为
eta_kpz，保证调度连续、训练稳定。
"""

import torch
from torch.optim.lr_scheduler import _LRScheduler


def count_parameters(model: torch.nn.Module) -> int:
    """统计模型可训练参数量 N。"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def kpz_lr_for(model: torch.nn.Module, base_lr: float) -> float:
    """计算 KPZ 标度律下的稳态学习率 eta = base_lr * N^(-2/3)。"""
    N = count_parameters(model)
    return base_lr * (N ** (-2.0 / 3.0))


class KPZScheduler(_LRScheduler):
    """KPZ 自动学习率调度器。

    参数
    ----
    optimizer : torch.optim.Optimizer
        优化器（初始 lr 仅作占位，会被调度器覆盖）。
    model : nn.Module
        目标模型（用于统计参数量 N）。
    base_lr : float
        基准学习率（KPZ 标度律的参考值）。
    warmup_steps : int
        线性 warmup 步数，通常取总训练步数的 1%~2%。
    """

    def __init__(
        self,
        optimizer,
        model: torch.nn.Module,
        base_lr: float,
        warmup_steps: int = 500,
        last_epoch: int = -1,
    ):
        self.N = count_parameters(model)
        self.base_lr = float(base_lr)
        self.kpz_lr = self.base_lr * (self.N ** (-2.0 / 3.0))
        self.warmup_steps = max(1, int(warmup_steps))
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        step = self._step_count  # 从 1 开始
        if step < self.warmup_steps:
            factor = step / self.warmup_steps
            return [self.kpz_lr * factor for _ in self.base_lrs]
        return [self.kpz_lr for _ in self.base_lrs]

    def get_kpz_lr(self) -> float:
        """返回稳态 KPZ 学习率。"""
        return self.kpz_lr

    def get_parameter_count(self) -> int:
        """返回模型参数量 N。"""
        return self.N
