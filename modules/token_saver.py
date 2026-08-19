"""
节省 Token 模块（Spectral Token Saver）
=======================================
基于论文谱能量集中定理的推理时 token 压缩工具：高维残差系统的信息能量
坍缩到 C-子空间（l<=2 低阶模态），因此**谱重要性高**的 token 承载核心
决策信息，谱重要性低的 token 是冗余/噪声，可以安全剪枝。

核心思想：
    Gamma_i = ||Pi_C(h_i)||^2 / ||h_i||^2
即第 i 个 token 的激活 h_i 在 C-子空间上的能量占比。Gamma_i 高 =>
该 token 的表示被低阶模态充分承载（核心 token）；Gamma_i 低 =>
该 token 携带大量高阶噪声（冗余 token）。

提供三个工具：
  1. spectral_token_importance : 逐 token 谱重要性打分
  2. SpectralTokenPruner       : 按谱重要性剪枝 token（上下文压缩）
  3. SpectralKVCache           : 谱重要性驱动的 KV 缓存驱逐（长序列推理）
  4. SpectralContextCompressor : 长上下文压缩（保留谱核心 token）

与 H2O/SnapKV 等注意力驱动的压缩不同，本模块用**谱几何**而非注意力分数
判断 token 重要性，无需训练、无需注意力分数，且与谱认知插件天然协同。
"""

import torch

from .spectral_gating import SpectralGate


def spectral_token_importance(
    H: torch.Tensor,
    gate: SpectralGate = None,
    n_components: int = 3,
) -> torch.Tensor:
    """计算每个 token 的谱重要性（C-子空间能量占比）。

    参数
    ----
    H : torch.Tensor
        token 激活/嵌入，形状 (B, d) 或 (d,)。
    gate : SpectralGate | None
        谱门控层（提供 C-子空间投影）。为 None 时自动构造。
    n_components : int
        C-子空间方向数（含均值）。

    返回
    ----
    torch.Tensor
        形状 (B,) 的逐 token 谱重要性分数，取值 [0, 1]。
    """
    H = H.float()
    if H.dim() == 1:
        H = H.unsqueeze(0)
    B, d = H.shape
    if B < 2:
        return torch.ones(B, dtype=H.dtype, device=H.device)

    if gate is None:
        gate = SpectralGate(d, strength=0.0, n_components=n_components)

    C_sub = gate.project_to_c_subspace(H)  # (B, d)
    num = (C_sub ** 2).sum(dim=-1)
    den = (H ** 2).sum(dim=-1).clamp(min=1e-12)
    return num / den


class SpectralTokenPruner:
    """按谱重要性剪枝 token。

    用法
    ----
    pruner = SpectralTokenPruner(keep_ratio=0.5)
    keep_idx, scores, stats = pruner.prune(H)
    H_pruned = H[keep_idx]
    """

    def __init__(
        self,
        keep_ratio: float = 0.5,
        threshold: float = None,
        n_components: int = 3,
    ):
        self.keep_ratio = keep_ratio
        self.threshold = threshold
        self.n_components = n_components

    def score(self, H: torch.Tensor) -> torch.Tensor:
        """返回逐 token 谱重要性分数。"""
        return spectral_token_importance(H, n_components=self.n_components)

    def prune(self, H: torch.Tensor):
        """剪枝 token。

        参数
        ----
        H : torch.Tensor
            token 嵌入，形状 (B, d)。

        返回
        ----
        keep_idx : torch.Tensor
            保留的 token 索引（升序）。
        scores : torch.Tensor
            逐 token 谱重要性分数。
        stats : dict
            压缩统计（保留数、压缩率、平均重要性等）。
        """
        H = H.float()
        if H.dim() == 1:
            H = H.unsqueeze(0)
        B = H.shape[0]
        scores = self.score(H)

        if self.threshold is not None:
            keep_mask = scores >= self.threshold
            keep_idx = keep_mask.nonzero(as_tuple=False).flatten()
        else:
            k = max(1, int(round(self.keep_ratio * B)))
            k = min(k, B)
            keep_idx = torch.topk(scores, k).indices.sort()[0]

        stats = {
            "original_tokens": B,
            "kept_tokens": int(keep_idx.shape[0]),
            "compression_ratio": B / max(int(keep_idx.shape[0]), 1),
            "space_saved": 1.0 - int(keep_idx.shape[0]) / max(B, 1),
            "mean_importance": float(scores.mean().item()),
            "kept_mean_importance": float(scores[keep_idx].mean().item())
            if keep_idx.numel() else 0.0,
        }
        return keep_idx, scores, stats


class SpectralKVCache:
    """谱重要性驱动的 KV 缓存（长序列推理时节省显存/token）。

    驱逐策略（三区域，类似 H2O 但用谱重要性替代注意力分数）：
      1. Sink tokens : 固定保留开头（BOS、系统提示等）
      2. Recent tokens : 固定保留末尾（局部上下文）
      3. Middle tokens : 按谱重要性保留 top-k（核心信息）

    参数
    ----
    max_cache_size : int
        最大缓存 token 数。
    sink_size : int
        固定保留的开头 token 数。
    recent_size : int
        固定保留的末尾 token 数。
    keep_ratio : float
        中间区域按谱重要性保留的比例。
    n_components : int
        C-子空间方向数。
    """

    def __init__(
        self,
        max_cache_size: int = 4096,
        sink_size: int = 4,
        recent_size: int = 512,
        keep_ratio: float = 0.5,
        n_components: int = 3,
    ):
        self.max_cache_size = max_cache_size
        self.sink_size = sink_size
        self.recent_size = recent_size
        self.keep_ratio = keep_ratio
        self.n_components = n_components

        self.k_cache = None
        self.v_cache = None
        self.total_tokens_seen = 0
        self.eviction_count = 0

    def reset(self):
        self.k_cache = None
        self.v_cache = None
        self.total_tokens_seen = 0
        self.eviction_count = 0

    def update(self, new_k: torch.Tensor, new_v: torch.Tensor):
        """追加新 KV 并视需要驱逐。

        参数
        ----
        new_k : torch.Tensor
            形状 (B, H, S, D)。
        new_v : torch.Tensor
            形状 (B, H, S, D)。

        返回
        ----
        k_cache, v_cache, stats
        """
        if self.k_cache is None:
            self.k_cache = new_k.clone()
            self.v_cache = new_v.clone()
        else:
            self.k_cache = torch.cat([self.k_cache, new_k], dim=2)
            self.v_cache = torch.cat([self.v_cache, new_v], dim=2)
        self.total_tokens_seen += new_k.shape[2]

        current = self.k_cache.shape[2]
        if current <= self.max_cache_size:
            return self.k_cache, self.v_cache, {
                "action": "append",
                "cache_size": current,
            }
        return self._evict()

    def _evict(self):
        """执行谱重要性驱动的三区域驱逐。"""
        B, H, S, D = self.k_cache.shape
        device = self.k_cache.device

        sink_len = min(self.sink_size, S)
        recent_start = max(sink_len, S - self.recent_size)
        mid_start, mid_end = sink_len, recent_start
        mid_size = mid_end - mid_start

        # 中间区域：按谱重要性保留 top-k
        if mid_size > 0:
            mid_k = self.k_cache[:, :, mid_start:mid_end, :]  # (B,H,M,D)
            # 展平为 (B*H*M, D) 计算逐 token 谱重要性
            flat = mid_k.reshape(-1, D)
            scores = spectral_token_importance(
                flat, n_components=self.n_components
            )  # (B*H*M,)
            scores = scores.reshape(B, H, mid_size)
            # 跨 batch/head 聚合重要性（取均值）
            agg = scores.mean(dim=(0, 1))  # (M,)
            k = max(1, int(round(self.keep_ratio * mid_size)))
            k = min(k, mid_size)
            mid_keep_rel = torch.topk(agg, k).indices.sort()[0]
            mid_keep = mid_start + mid_keep_rel
        else:
            mid_keep = torch.empty(0, dtype=torch.long, device=device)

        sink_keep = torch.arange(0, sink_len, device=device)
        recent_keep = torch.arange(recent_start, S, device=device)
        keep = torch.cat([sink_keep, mid_keep, recent_keep]).unique().sort()[0]

        self.k_cache = self.k_cache[:, :, keep, :]
        self.v_cache = self.v_cache[:, :, keep, :]
        self.eviction_count += 1

        new_size = self.k_cache.shape[2]
        stats = {
            "action": "evict",
            "old_size": S,
            "new_size": new_size,
            "sink_kept": int(sink_len),
            "recent_kept": int(S - recent_start),
            "middle_kept": int(mid_keep.shape[0]),
            "compression_ratio": S / max(new_size, 1),
            "space_saved": 1.0 - new_size / max(S, 1),
            "eviction_count": self.eviction_count,
        }
        return self.k_cache, self.v_cache, stats

    def get_cache(self):
        return self.k_cache, self.v_cache

    def get_stats(self):
        return {
            "cache_size": self.k_cache.shape[2] if self.k_cache is not None else 0,
            "total_tokens_seen": self.total_tokens_seen,
            "eviction_count": self.eviction_count,
            "overall_compression": self.total_tokens_seen
            / max(self.k_cache.shape[2] if self.k_cache is not None else 1, 1),
        }


class SpectralContextCompressor:
    """长上下文压缩：保留谱核心 token，丢弃冗余 token。

    用法
    ----
    compressor = SpectralContextCompressor(keep_ratio=0.5)
    H_compressed, keep_idx, stats = compressor.compress(H)
    """

    def __init__(
        self,
        keep_ratio: float = 0.5,
        threshold: float = None,
        n_components: int = 3,
    ):
        self.pruner = SpectralTokenPruner(
            keep_ratio=keep_ratio,
            threshold=threshold,
            n_components=n_components,
        )

    def compress(self, H: torch.Tensor):
        """压缩上下文。

        参数
        ----
        H : torch.Tensor
            token 嵌入，形状 (S, D) 或 (B, S, D)。

        返回
        ----
        H_compressed : torch.Tensor
            压缩后的嵌入（与输入同维）。
        keep_idx : torch.Tensor
            保留的 token 索引。
        stats : dict
            压缩统计。
        """
        squeeze = False
        if H.dim() == 2:
            H = H.unsqueeze(0)
            squeeze = True
        B, S, D = H.shape

        # 逐 batch 压缩
        all_keep = []
        all_scores = []
        for b in range(B):
            keep_idx, scores, stats = self.pruner.prune(H[b])
            all_keep.append(keep_idx)
            all_scores.append(scores)

        # 统一保留数（取各 batch 的最小保留数，保证可堆叠）
        min_keep = min(int(k.shape[0]) for k in all_keep)
        H_out = torch.stack(
            [H[b][all_keep[b][:min_keep]] for b in range(B)], dim=0
        )
        keep_idx = all_keep[0][:min_keep]
        if squeeze:
            H_out = H_out[0]

        stats = {
            "original_tokens": S,
            "kept_tokens": min_keep,
            "compression_ratio": S / max(min_keep, 1),
            "space_saved": 1.0 - min_keep / max(S, 1),
            "mean_importance": float(
                torch.stack([s.mean() for s in all_scores]).mean().item()
            ),
        }
        return H_out, keep_idx, stats
