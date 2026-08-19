"""
谱认知增强插件（Spectral Cognition Plugin）核心模块
====================================================
基于论文《基于高维谱几何和Gegenbauer背景研究下的AI决策认知原理性研究》
的通用 AI 增强插件。可包装任意 PyTorch 模型，提供：

  1. 谱分析 (spectral_analysis)   —— SPL 谱投影透镜，测量 C-子空间能量占比 Gamma
  2. 谱门控 (spectral_gating)     —— 推理时增强 C-子空间，提升鲁棒性
  3. 谱正则化 (spectral_regularizer) —— 训练时约束激活集中于 C-子空间，提升泛化
  4. 谱记忆 (spectral_memory)     —— 存储/检索 C-子空间指纹，实现短期记忆
  5. 节省 token (token_saver)     —— 谱重要性驱动的 token 剪枝与 KV 压缩
"""

from .gegenbauer import (
    gegenbauer,
    gegenbauer_basis,
    gegenbauer_norm_sq,
    hypersphere_volume,
    master_formula_R,
)
from .spectral_analysis import SPL
from .spectral_gating import SpectralGate, SpectralGateLayer
from .spectral_regularizer import (
    spectral_regularization_loss,
    spectral_anchor_regularization,
)
from .spectral_memory import SpectralMemory
from .plugin import SpectralCognitionPlugin
from .token_saver import (
    spectral_token_importance,
    SpectralTokenPruner,
    SpectralKVCache,
    SpectralContextCompressor,
)
from .kpz_scheduler import (
    count_parameters,
    kpz_lr_for,
    KPZScheduler,
)
from .spectral_pruning import (
    LowRankLinear,
    spectral_rank_analysis,
    spectral_prune,
    spectral_compress,
    finetune,
)
from .spectral_steering import (
    spectral_direction,
    direction_similarity,
    detect_direction_shift,
    spectral_steer,
    steer_logits,
)

from .quick_gamma import compute_gamma_pca, register_gamma_hooks, gamma_report
from .training_monitor import TrainingMonitor, monitor_from_model

__version__ = "1.2.0"
__all__ = [
    "gegenbauer",
    "gegenbauer_basis",
    "gegenbauer_norm_sq",
    "hypersphere_volume",
    "master_formula_R",
    "SPL",
    "SpectralGate",
    "SpectralGateLayer",
    "spectral_regularization_loss",
    "spectral_anchor_regularization",
    "SpectralMemory",
    "SpectralCognitionPlugin",
    "spectral_token_importance",
    "SpectralTokenPruner",
    "SpectralKVCache",
    "SpectralContextCompressor",
    "count_parameters",
    "kpz_lr_for",
    "KPZScheduler",
    "LowRankLinear",
    "spectral_rank_analysis",
    "spectral_prune",
    "spectral_compress",
    "finetune",
    "spectral_direction",
    "direction_similarity",
    "detect_direction_shift",
    "spectral_steer",
    "steer_logits",
    "compute_gamma_pca",
    "register_gamma_hooks",
    "gamma_report",
    "TrainingMonitor",
    "monitor_from_model",
]
