"""
谱门控层（Spectral Gate）
=========================
基于论文第6.2节与第8.3.2节：通过增强 C-子空间（l<=2 的低阶模态）分量，
使模型聚焦于承载因果决策信息的核心几何方向，抑制高阶冗余噪声。

C-子空间的工程近似：
    n=0 常数模态  -> 激活均值方向 mu
    n=1 偶极模态  -> 第一主成分方向 v1
    n=2 四极模态  -> 第二主成分方向 v2

门控操作（论文8.3.2 谱门控）：
    H_gated = H + strength * (Pi_C H - H)
其中 Pi_C H = mu + (H-mu) 在 [v1, v2] 上的投影。

strength=0 时无操作；strength=1 时完全投影到 C-子空间（论文 H-消融，
实验五显示性能保持 93-99%）。
"""

import torch
import torch.nn as nn


class SpectralGate(nn.Module):
    """可插入任意模型的谱门控层。

    参数
    ----
    d : int
        特征维度。
    strength : float
        门控强度，[0, 1]，默认 1.0（完全投影到 C-子空间）。
    n_components : int
        C-子空间方向数（含均值），默认 3（n=0,1,2）。
    """

    def __init__(self, d: int, strength: float = 1.0, n_components: int = 3):
        super().__init__()
        self.d = d
        self.strength = strength
        self.n_components = max(1, int(n_components))
        self.eps = 1e-12

    def project_to_c_subspace(self, H: torch.Tensor) -> torch.Tensor:
        """将激活投影到 C-子空间（均值 + 前 n_components-1 个主方向）。"""
        H = H.float()
        B, d = H.shape
        if B < 2:
            return H

        # n=0：均值方向
        mu = H.mean(dim=0, keepdim=True)
        Hc = H - mu

        # n=1,2,...：主成分方向（SVD）
        k = min(self.n_components - 1, B, d)
        if k <= 0:
            return mu.expand_as(H)

        try:
            if d > B:
                # 高维低样本（如 token 数 < 隐藏维）：直接对 Hc (B×d) 做 SVD，
                # 避免构造 d×d 协方差矩阵（O(d³) 在 CPU 上极慢）。
                # 右奇异向量 Vt[:k] 即主方向，与协方差特征向量一致。
                _, _, Vt = torch.linalg.svd(Hc, full_matrices=False)
                V = Vt[:k].t().detach()  # (d, k) 主方向
            else:
                # 用协方差矩阵的特征分解更稳定（d x d）
                cov = Hc.t() @ Hc / max(B - 1, 1)  # (d, d)
                _, _, Vt = torch.linalg.svd(cov, full_matrices=False)
                # detach：固定投影方向，避免 SVD 反向传播在近奇异协方差下
                # 产生 NaN 梯度（1/(σ_i²-σ_j²) 项爆炸）。梯度只经线性投影回传。
                V = Vt[:k].t().detach()  # (d, k) 主方向
        except Exception:
            return H

        # 投影到主方向
        proj = (Hc @ V) @ V.t()  # (B, d)
        return mu + proj

    def forward(self, H: torch.Tensor) -> torch.Tensor:
        """门控：H_gated = H + strength * (Pi_C H - H)。"""
        if self.strength <= 0.0:
            return H
        C_sub = self.project_to_c_subspace(H)
        return H + self.strength * (C_sub - H)


class SpectralGateLayer(nn.Module):
    """包装 SpectralGate 使其可作为 nn.Sequential 的一层插入。"""

    def __init__(self, d: int, strength: float = 1.0, n_components: int = 3):
        super().__init__()
        self.gate = SpectralGate(d, strength, n_components)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.gate(x)
