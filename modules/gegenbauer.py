"""
Gegenbauer 多项式谱基模块
================================
基于论文《基于高维谱几何和Gegenbauer背景研究下的AI决策认知原理性研究》
第2.3节。

核心对象：超球面 S^{d-1} 上的 Gegenbauer 多项式 C_n^{(alpha)}(x)，
其中 alpha = d/2 - 1。它们是超球面拉普拉斯算子本征函数的径向部分，
构成 L^2(S^{d-1}) 的正交完备基。

递推关系（论文定义2.4）：
    C_0^{(alpha)}(x) = 1
    C_1^{(alpha)}(x) = 2 alpha x
    (n+1) C_{n+1}^{(alpha)}(x) = 2(n+alpha) x C_n^{(alpha)}(x)
                                - (n+2alpha-1) C_{n-1}^{(alpha)}(x)
"""

import torch


def gegenbauer(n: int, alpha: float, x: torch.Tensor) -> torch.Tensor:
    """计算第 n 阶 Gegenbauer 多项式 C_n^{(alpha)}(x)。

    参数
    ----
    n : int
        多项式阶数（>= 0）。
    alpha : float
        Gegenbauer 参数，超球面情形下 alpha = d/2 - 1。
    x : torch.Tensor
        自变量，任意形状，取值通常在 [-1, 1]。

    返回
    ----
    torch.Tensor
        与 x 同形状的 C_n^{(alpha)}(x)。
    """
    if n < 0:
        raise ValueError(f"n 必须 >= 0，得到 {n}")
    if n == 0:
        return torch.ones_like(x)
    if n == 1:
        return 2.0 * alpha * x

    c_prev = torch.ones_like(x)          # C_0
    c_curr = 2.0 * alpha * x             # C_1
    for k in range(1, n):
        # 由 C_{k-1}, C_k 计算 C_{k+1}
        c_next = (
            2.0 * (k + alpha) * x * c_curr
            - (k + 2.0 * alpha - 1.0) * c_prev
        ) / (k + 1.0)
        c_prev, c_curr = c_curr, c_next
    return c_curr


def gegenbauer_basis(
    N_max: int, alpha: float, x: torch.Tensor
) -> torch.Tensor:
    """一次性计算 0..N_max 阶 Gegenbauer 多项式。

    参数
    ----
    N_max : int
        最大阶数。
    alpha : float
        Gegenbauer 参数。
    x : torch.Tensor
        自变量，形状 (..., B)。

    返回
    ----
    torch.Tensor
        形状 (N_max+1, ..., B)，第 n 行是 C_n^{(alpha)}(x)。
    """
    if N_max < 0:
        raise ValueError(f"N_max 必须 >= 0，得到 {N_max}")

    basis = [torch.ones_like(x)]  # C_0
    if N_max >= 1:
        basis.append(2.0 * alpha * x)  # C_1

    c_prev = basis[0]
    c_curr = basis[1] if N_max >= 1 else None
    for k in range(1, N_max):
        c_next = (
            2.0 * (k + alpha) * x * c_curr
            - (k + 2.0 * alpha - 1.0) * c_prev
        ) / (k + 1.0)
        c_prev, c_curr = c_curr, c_next
        basis.append(c_curr)

    return torch.stack(basis, dim=0)


def gegenbauer_norm_sq(n: int, alpha: float) -> float:
    """Gegenbauer 多项式在权重 (1-x^2)^{alpha-1/2} 下的 L^2 范数平方。

    论文定义2.4 的正交性常数：
        ||C_n^{(alpha)}||^2 = pi 2^{1-2alpha} Gamma(n+2alpha)
                              / (n! (n+alpha) Gamma^2(alpha))
    """
    import math
    if alpha <= 0.0:
        # alpha<=0 时 Gegenbauer 退化（d<=2），返回平凡范数
        return 1.0
    return (
        math.pi * 2.0 ** (1.0 - 2.0 * alpha)
        * math.exp(math.lgamma(n + 2.0 * alpha))
        / (math.exp(math.lgamma(n + 1.0)) * (n + alpha) * math.exp(math.lgamma(alpha)) ** 2)
    )


def gegenbauer_basis_normalized(
    N_max: int, alpha: float, x: torch.Tensor
) -> torch.Tensor:
    """计算 0..N_max 阶归一化 Gegenbauer 多项式（正交归一基）。

    归一化：C_tilde_n = C_n / sqrt(||C_n||^2)，使得
        <C_tilde_n, C_tilde_m> = delta_nm
    这是 SPL 谱能量计算正确性的关键（论文 Parseval 恒等式）。
    """
    basis = gegenbauer_basis(N_max, alpha, x)  # (N_max+1, ...)
    norms = torch.tensor(
        [gegenbauer_norm_sq(n, alpha) for n in range(N_max + 1)],
        dtype=x.dtype, device=x.device,
    ).sqrt().view(-1, *([1] * (x.dim())))
    return basis / (norms + 1e-12)


def hypersphere_volume(d: int) -> float:
    """超球面 S^{d-1} 的表面积 Vol(S^{d-1}) = 2 pi^{d/2} / Gamma(d/2)。"""
    import math
    return 2.0 * math.pi ** (d / 2.0) / math.lgamma(d / 2.0)


def master_formula_R(d: int) -> float:
    """母公式 R(d) = Vol(S^{d-1}) / (4 d^2) = pi^{d/2} / (2 d^2 Gamma(d/2))。

    论文定义2.3：高维极限下 R(d) 以超指数速度坍缩至 0，
    是谱能量集中定理的几何根源（Lévy 测度集中）。
    """
    return hypersphere_volume(d) / (4.0 * d * d)
