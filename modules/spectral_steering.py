"""
谱方向匹配与谱干预（Spectral Steering / SDRT）
================================================
基于论文 C-子空间方向承载因果决策信息的结论，提供两类推理时能力：

1. 方向匹配（AI 安全/意图检测）
   计算激活在 C-子空间的主导方向，通过方向余弦相似度检测
   "策略偏移"或"隐藏意图"——当模型被注入恶意指令时，其内部
   表征方向会发生可测量的旋转，可在输出有害内容前预警。

2. 谱干预（SDRT：Spectral Direction Redirection）
   将激活向目标几何方向引导，实现可控生成/行为校准。
   通过增强目标方向分量、抑制其他方向，引导模型按指定方式思考。

均为推理时前向操作，不更新任何参数。
"""

import torch
import torch.nn.functional as F


def spectral_direction(H: torch.Tensor, n_components: int = 1) -> torch.Tensor:
    """计算激活的 C-子空间主导方向（前 n_components 个主成分）。

    参数
    ----
    H : torch.Tensor
        激活张量，形状 (B, d)。
    n_components : int
        返回的主方向数。

    返回
    ----
    torch.Tensor
        形状 (n_components, d) 的主方向（按方差降序）。
    """
    H = H.float()
    if H.dim() == 1:
        H = H.unsqueeze(0)
    B, d = H.shape
    if B < 2:
        return F.normalize(H.mean(dim=0, keepdim=True), dim=-1)
    Hc = H - H.mean(dim=0, keepdim=True)
    cov = Hc.t() @ Hc / max(B - 1, 1)
    try:
        _, _, Vt = torch.linalg.svd(cov, full_matrices=False)
    except Exception:
        return F.normalize(H.mean(dim=0, keepdim=True), dim=-1)
    k = min(n_components, d)
    return Vt[:k]  # (k, d)


def direction_similarity(d1: torch.Tensor, d2: torch.Tensor) -> float:
    """两个方向向量的余弦相似度（绝对值，方向无关）。"""
    d1 = F.normalize(d1.float().reshape(-1), dim=0)
    d2 = F.normalize(d2.float().reshape(-1), dim=0)
    return float((d1 * d2).sum().abs().item())


def detect_direction_shift(
    H: torch.Tensor,
    reference_direction: torch.Tensor,
    threshold: float = 0.5,
) -> dict:
    """检测激活方向相对参考方向的偏移（越狱/意图检测）。

    参数
    ----
    H : torch.Tensor
        当前激活，形状 (B, d)。
    reference_direction : torch.Tensor
        正常行为的参考方向（形状 (d,) 或 (1, d)）。
    threshold : float
        相似度阈值，低于该值判定为"偏移/异常"。

    返回
    ----
    dict : {similarity, is_shift, direction}
    """
    cur = spectral_direction(H, n_components=1)[0]
    sim = direction_similarity(cur, reference_direction)
    return {
        "similarity": sim,
        "is_shift": sim < threshold,
        "direction": cur,
    }


def spectral_steer(
    H: torch.Tensor,
    target_direction: torch.Tensor,
    strength: float = 0.5,
) -> torch.Tensor:
    """谱干预（SDRT）：将激活向目标方向引导。

    H_steered = H + strength * (proj_target(H) - H)
    其中 proj_target(H) = (H · v) v 是 H 在目标方向 v 上的投影。

    参数
    ----
    H : torch.Tensor
        激活张量，形状 (B, d)。
    target_direction : torch.Tensor
        目标方向，形状 (d,) 或 (1, d)。
    strength : float
        干预强度 [0, 1]，0 无操作，1 完全投影到目标方向。

    返回
    ----
    torch.Tensor
        干预后的激活，形状与 H 相同。
    """
    if strength <= 0.0:
        return H
    H = H.float()
    v = F.normalize(target_direction.float().reshape(-1), dim=0)
    proj = (H @ v).unsqueeze(1) * v  # (B, d)
    return H + strength * (proj - H)


def steer_logits(
    logits: torch.Tensor,
    target_class: int,
    n_classes: int,
    strength: float = 0.5,
    boost: float = 5.0,
) -> torch.Tensor:
    """对 logits 做谱干预：增强目标类方向，抑制其他类。

    采用 logit 偏置法（可控生成的标准技术）：在目标类 logit 上
    叠加正偏置，等价于把输出方向拉向目标类方向。

    参数
    ----
    logits : torch.Tensor
        形状 (B, n_classes)。
    target_class : int
        要引导的目标类别（可为标量或形状 (B,) 的张量）。
    n_classes : int
        类别数。
    strength : float
        干预强度 [0, 1]。
    boost : float
        目标类偏置量（越大引导越强）。

    返回
    ----
    torch.Tensor
        干预后的 logits。
    """
    if strength <= 0.0:
        return logits
    bias = torch.zeros_like(logits)
    if torch.is_tensor(target_class):
        bias.scatter_(1, target_class.unsqueeze(1), boost)
    else:
        bias[:, target_class] = boost
    return logits + strength * bias
