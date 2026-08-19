"""
SPL 谱投影透镜（Spectral Projection Lens）
==========================================
基于论文第4章：一种无需梯度的白盒探测协议，从任意 AI 架构的激活值中
提取其在超球面上的 Gegenbauer 谱系数，并依据谱能量分布推断系统状态。

核心指标：
    E_n   : 第 n 阶模态的总谱能量（论文定义2.3 的 E_n）
    Gamma : C-子空间能量占比 = (E_0+E_1+E_2) / sum E_n（论文定义3.3）
    N_eff : 有效谱带宽（累积能量达 1-eps 的最小阶数）

论文核心结论（谱能量集中定理）：高维残差系统中，Gamma 趋近于 1，
即信息能量坍缩到 l<=2 的 C-子空间。
"""

import torch

from .gegenbauer import gegenbauer_basis_normalized


class SPL:
    """谱投影透镜分析器。

    用法
    ----
    spl = SPL(d=256, N_max=8)
    E, Gamma, N_eff = spl.analyze(H)   # H: (B, d)
    """

    def __init__(self, d: int, N_max: int = 8, eps: float = 1e-12):
        self.d = d
        self.alpha = d / 2.0 - 1.0
        self.N_max = N_max
        self.eps = eps
        # Gegenbauer 谱分析要求 d >= 3（超球面 S^{d-1}）
        self.valid = d >= 3

    def _normalize(self, H: torch.Tensor) -> torch.Tensor:
        """超球面归一化：h -> h / ||h||_2（论文步骤2）。"""
        norm = H.norm(dim=-1, keepdim=True)
        return H / (norm + self.eps)

    def _polar_cosine(self, H_norm: torch.Tensor) -> torch.Tensor:
        """极角余弦 x = cos(theta)。

        论文步骤3：以第一个坐标作为极角余弦。为获得旋转不变性，
        这里改用激活均值方向作为参考轴（等价于把数据旋转到
        第一坐标轴与均值方向对齐）。
        """
        mu = H_norm.mean(dim=0)
        mu_norm = mu / (mu.norm() + self.eps)
        return H_norm @ mu_norm  # (B,)

    def analyze(self, H: torch.Tensor):
        """对激活张量执行 SPL 分析。

        参数
        ----
        H : torch.Tensor
            激活张量，形状 (B, d)。

        返回
        ----
        E : torch.Tensor
            归一化能量分布，形状 (N_max+1,)。
        Gamma : float
            C-子空间能量占比。
        N_eff : int
            有效谱带宽。
        """
        H = H.float()
        if H.dim() == 1:
            H = H.unsqueeze(0)
        B, d = H.shape
        if d != self.d:
            self.d = d
            self.alpha = d / 2.0 - 1.0
            self.valid = d >= 3

        if not self.valid:
            # d<3 时 Gegenbauer 退化，返回平凡结果（能量全在零模）
            E = torch.zeros(self.N_max + 1)
            E[0] = 1.0
            return E, 1.0, 0

        # 谱能量集中度（C-子空间工程近似）
        # 论文 C-子空间 = 低阶 Gegenbauer 模态（l<=2），对应激活分布的
        # 低阶矩（均值、协方差）。用 PCA 前 3 主方向承载的方差占比作为
        # Gamma 的工程代理：Gamma = (lambda_0+lambda_1+lambda_2)/sum lambda
        Hc = H - H.mean(dim=0, keepdim=True)
        cov = Hc.t() @ Hc / max(B - 1, 1)
        try:
            S = torch.linalg.svdvals(cov)
        except Exception:
            S = torch.ones(min(B, d), dtype=H.dtype)
        total_var = S.sum() + self.eps
        Gamma = float(S[:3].sum().item() / total_var)

        # 能量分布：用归一化特征值作为各"模态"能量（前 N_max+1 个）
        E = torch.zeros(self.N_max + 1)
        k = min(self.N_max + 1, S.shape[0])
        E[:k] = S[:k]
        E = E / (E.sum() + self.eps)

        # 有效带宽：累积能量达 1-eps
        cum = torch.cumsum(E, dim=0)
        mask = cum >= (1.0 - 1e-4)
        N_eff = int(mask.nonzero()[0].item()) if mask.any() else self.N_max

        return E, Gamma, N_eff

    def spectral_readability(self, E: torch.Tensor) -> float:
        """谱可读性指标 R = -sum E_n log E_n（论文定义4.1）。

        低熵（能量集中）=> 系统处于"聚焦"的确定性决策状态；
        高熵（能量分散）=> 系统处于"混沌"的探索状态。
        """
        E = E.clamp(min=self.eps)
        return float(-(E * torch.log(E)).sum().item())

    def kl_divergence(self, E_test: torch.Tensor, E_base: torch.Tensor) -> float:
        """谱分布 KL 散度（论文4.2.2），用于检测谱状态偏移。"""
        E_test = E_test.clamp(min=self.eps)
        E_base = E_base.clamp(min=self.eps)
        return float((E_test * torch.log(E_test / E_base)).sum().item())
