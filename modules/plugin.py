"""
谱认知增强插件主类（Spectral Cognition Plugin）
===============================================
基于论文《基于高维谱几何和Gegenbauer背景研究下的AI决策认知原理性研究》
的通用 AI 增强插件。可包装任意 PyTorch 模型，提供：

  1. SPL 谱分析    —— 实时监测模型内部 C-子空间谱状态（Gamma、能量分布）
  2. 谱门控增强    —— 推理时增强 C-子空间，聚焦因果决策方向
  3. 谱正则化      —— 训练时约束激活集中于 C-子空间，提升泛化
  4. 谱记忆        —— 存储 C-子空间指纹，实现跨输入的谱状态检索

论文核心依据：
  - 谱能量集中定理：高维残差系统信息能量坍缩到 l<=2 的 C-子空间
  - C-子空间承载因果决策信息，高阶模态是冗余细节
  - 增强 C-子空间可提升决策质量（H-消融保持 93-99% 性能）
"""

import torch
import torch.nn as nn

from .spectral_analysis import SPL
from .spectral_gating import SpectralGate
from .spectral_regularizer import spectral_regularization_loss
from .spectral_memory import SpectralMemory


class SpectralCognitionPlugin:
    """谱认知增强插件：包装任意 PyTorch 模型。

    参数
    ----
    model : nn.Module
        目标模型。
    layer_names : list[str] | None
        要挂钩的层名（通过 model.get_submodule 访问）。
        若为 None，自动选择所有线性/卷积层。
    N_max : int
        SPL 最大 Gegenbauer 阶数。
    gate_strength : float
        谱门控强度，[0, 1]。
    """

    def __init__(
        self,
        model: nn.Module,
        layer_names=None,
        N_max: int = 8,
        gate_strength: float = 0.3,
        max_dim: int = 8192,
    ):
        self.model = model
        self.N_max = N_max
        self.gate_strength = gate_strength
        # 跳过输出维度过大的层（如 lm_head 的 151936 维 logits），
        # 避免谱分析在超大维度上开销过高且无意义
        self.max_dim = max_dim

        if layer_names is None:
            layer_names = self._auto_layer_names(model)
        self.layer_names = list(layer_names)

        self.spls = {}
        self.gates = {}
        self.activations = {}
        self._hooks = []
        self.gate_enabled = False
        self.memory = SpectralMemory()

        self._register_hooks()

    # ------------------------------------------------------------------
    # 内部工具
    # ------------------------------------------------------------------
    @staticmethod
    def _auto_layer_names(model: nn.Module):
        names = []
        for name, mod in model.named_modules():
            if isinstance(mod, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d)):
                names.append(name)
        return names

    @staticmethod
    def _infer_dim(mod: nn.Module) -> int:
        for p in mod.parameters():
            return p.shape[-1]
        return 64

    def _register_hooks(self):
        for name in self.layer_names:
            try:
                mod = self.model.get_submodule(name)
            except AttributeError:
                continue
            d = self._infer_dim(mod)
            if d < 3:
                # Gegenbauer 谱分析要求 d >= 3（超球面 S^{d-1}），
                # d=2 时 alpha=0 会退化，跳过该层
                continue
            self.spls[name] = SPL(d=d, N_max=self.N_max)
            self.gates[name] = SpectralGate(d, strength=self.gate_strength)

            def make_hook(nm):
                def hook(module, inp, out):
                    # 提取激活（支持 tuple 输出）
                    H = out[0] if isinstance(out, tuple) else out
                    orig_dtype = H.dtype
                    orig_shape = H.shape
                    # 保持与模型权重一致的 dtype（如 float16），
                    # 避免下游层 F.linear 出现 float32 输入 vs float16 权重不匹配
                    H = H.to(module.weight.dtype)
                    if H.dim() > 2:
                        # (B, seq, d) -> (B*seq, d)：每个 token 作为一个样本，
                        # 使谱分析在 batch=1 时也能得到有意义的协方差/Gamma
                        H = H.reshape(-1, H.shape[-1])
                    if H.shape[-1] > self.max_dim:
                        # 跳过超大输出层（如 lm_head logits）
                        return out
                    if self.gate_enabled and nm in self.gates:
                        # 门控内部用 float32 计算，输出转回原 dtype 并恢复
                        # 原始形状（如 (B, seq, d)），避免破坏残差连接
                        H_gated = self.gates[nm](H).to(orig_dtype)
                        H_gated = H_gated.reshape(orig_shape)
                        if isinstance(out, tuple):
                            out = (H_gated,) + out[1:]
                        else:
                            out = H_gated
                    # 不 detach：供谱正则化损失回传梯度。
                    # 推理时 analyze() 用 torch.no_grad() 包裹，不建图。
                    # 始终存 2D (B*seq, d) 供 SPL 分析（3D 会导致解包错误）
                    self.activations[nm] = H
                    return out
                return hook

            h = mod.register_forward_hook(make_hook(name))
            self._hooks.append(h)

    # ------------------------------------------------------------------
    # 谱分析
    # ------------------------------------------------------------------
    def analyze(self, x, store_memory: bool = True):
        """前向传播并分析各层谱状态。

        返回
        ----
        dict : {layer_name: (E, Gamma, N_eff)}
        """
        self.activations.clear()
        with torch.no_grad():
            self.model(x)
        results = {}
        for name, H in self.activations.items():
            E, Gamma, N_eff = self.spls[name].analyze(H)
            results[name] = (E, Gamma, N_eff)
            if store_memory:
                self.memory.store(name, E, Gamma, N_eff)
        return results

    def spectral_report(self, x):
        """生成可读的谱状态报告。"""
        results = self.analyze(x, store_memory=False)
        lines = ["=== 谱认知状态报告 ==="]
        for name, (E, Gamma, N_eff) in results.items():
            R = self.spls[name].spectral_readability(E)
            lines.append(
                f"层 {name}: Gamma={Gamma:.4f}  N_eff={N_eff}  "
                f"可读性R={R:.4f}  E0={E[0]:.3f} E1={E[1]:.3f} E2={E[2]:.3f}"
            )
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # 谱门控
    # ------------------------------------------------------------------
    def enable_gate(self, strength: float = None):
        """启用谱门控（推理时增强 C-子空间）。"""
        if strength is not None:
            self.gate_strength = strength
            for g in self.gates.values():
                g.strength = strength
        self.gate_enabled = True

    def disable_gate(self):
        """禁用谱门控。"""
        self.gate_enabled = False

    # ------------------------------------------------------------------
    # 谱正则化
    # ------------------------------------------------------------------
    def regularization_loss(self, task_loss: torch.Tensor, lambda_reg: float = 1.0):
        """在训练时叠加谱正则化损失（基于最近一次前向的激活）。"""
        total = task_loss
        for name, H in self.activations.items():
            if name in self.gates:
                total = total + spectral_regularization_loss(
                    H, self.gates[name], lambda_reg
                )
        return total

    # ------------------------------------------------------------------
    # 谱记忆检索
    # ------------------------------------------------------------------
    def retrieve_context(self, x, top_k: int = 3):
        """检索与当前输入谱状态最相近的历史记忆。"""
        self.activations.clear()
        with torch.no_grad():
            self.model(x)
        results = {}
        for name, H in self.activations.items():
            E, Gamma, N_eff = self.spls[name].analyze(H)
            results[name] = self.memory.retrieve(E, top_k)
        return results

    # ------------------------------------------------------------------
    # 清理
    # ------------------------------------------------------------------
    def close(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
