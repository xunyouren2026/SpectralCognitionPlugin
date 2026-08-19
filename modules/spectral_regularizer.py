"""
谱正则化损失（Spectral Regularization）
=======================================
基于论文第6.2.2节与第8.3.2节：在训练时施加 C-子空间约束，
鼓励每一层的激活尽可能接近其 C-子空间投影，从而：
  1. 提升可解释性（信息集中在低阶模态）；
  2. 提升泛化能力（抑制高阶噪声过拟合）；
  3. 为后续谱压缩（85x 压缩比、93.7% 性能保持）奠定基础。

损失形式（论文8.3.2 方法二）：
    L_spec = || H - Pi_C H ||_F^2
"""

import torch

from .spectral_gating import SpectralGate


def spectral_regularization_loss(
    H: torch.Tensor,
    gate: SpectralGate,
    lambda_reg: float = 1.0,
) -> torch.Tensor:
    """计算谱正则化损失。

    参数
    ----
    H : torch.Tensor
        激活张量，形状 (B, d)。
    gate : SpectralGate
        谱门控层（提供 C-子空间投影）。
    lambda_reg : float
        正则化强度。

    返回
    ----
    torch.Tensor
        标量损失。
    """
    C_sub = gate.project_to_c_subspace(H)
    # 归一化：相对残差（尺度不变），避免激活量级影响损失
    denom = (H ** 2).mean().clamp(min=1e-8)
    loss = ((H - C_sub) ** 2).mean() / denom
    return lambda_reg * loss


def spectral_anchor_regularization(
    H: torch.Tensor,
    anchor: torch.Tensor,
    lambda_reg: float = 1.0,
) -> torch.Tensor:
    """谱锚点正则化（论文8.2.3 策略一）。

    在连续学习/微调中，将当前激活的谱状态约束在基准锚点附近，
    防止 C-子空间谱方向不可逆漂移（灾难性遗忘的几何机制）。
    """
    loss = ((H - anchor) ** 2).mean()
    return lambda_reg * loss
