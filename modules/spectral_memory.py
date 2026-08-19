"""
谱记忆（Spectral Memory）
=========================
基于论文第7章：存储输入对应的 C-子空间谱指纹（Gamma、能量分布、主导方向），
支持按谱相似度检索——用于上下文增强与状态监控。

谱指纹 = 模型某层激活在 C-子空间上的投影系数（低维向量）。
检索时按谱能量分布的余弦相似度匹配最相近的历史记忆。
"""

import torch


class SpectralMemory:
    """C-子空间谱记忆。

    存储输入对应的谱指纹（Gamma、能量分布、主导方向），
    支持按谱相似度检索——用于上下文增强与状态监控。
    """

    def __init__(self, capacity: int = 1024):
        self.capacity = capacity
        self.fingerprints = []  # list of dict

    def store(self, key, E, Gamma, N_eff, direction=None):
        entry = {
            "key": key,
            "E": E.detach().cpu().clone() if torch.is_tensor(E) else E,
            "Gamma": Gamma,
            "N_eff": N_eff,
            "direction": direction,
        }
        self.fingerprints.append(entry)
        if len(self.fingerprints) > self.capacity:
            self.fingerprints.pop(0)

    def retrieve(self, E, top_k: int = 3):
        """按谱能量分布相似度（余弦）检索最相近的记忆。"""
        if not self.fingerprints:
            return []
        E = E.detach().cpu().float()
        E = E / (E.norm() + 1e-12)
        scored = []
        for entry in self.fingerprints:
            e = torch.as_tensor(entry["E"]).float()
            e = e / (e.norm() + 1e-12)
            sim = float((E * e).sum().item())
            scored.append((sim, entry))
        scored.sort(key=lambda t: -t[0])
        return scored[:top_k]

    def clear(self):
        self.fingerprints.clear()
