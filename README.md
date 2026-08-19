# Spectral Cognition Plugin

基于论文《基于高维谱几何和Gegenbauer背景研究下的AI决策认知原理性研究》
的高维谱认知增强插件。核心思想：高维残差系统的信息能量必然坍缩到
Gegenbauer 低阶模态（l<=2）张成的 **C-子空间**。插件从推理时的中间激活中
提取该几何结构，用于感知模型内部状态、压缩冗余 token、检测输出方向偏移，
并为模型接入机制提供数学基础。

## 能力

| 模块 | 能力 |
|------|------|
| `SPL` 谱分析 | 计算激活在 C-子空间的能量占比（Gamma 值） |
| 谱门控 | 推理时增强 C 分量、抑制高阶噪声，提升鲁棒性 |
| 谱正则化 | 训练时约束激活集中于 C 子空间，抑制对噪声标签过拟合 |
| 谱记忆 | 存取 C-子空间谱指纹，实现跨输入短期记忆 |
| Token 剪枝 / KV 缓存 / 上下文压缩 | 按谱重要性压缩序列与缓存，节省推理成本 |
| 谱剪枝 | SVD 低秩压缩，减参数减显存 |
| 方向匹配 | 检测输出方向偏移（可疑/越狱输入护栏） |
| 谱干预 (SDRT) | 将激活/logits 引导到目标几何方向 |
| KPZ 调度器 | 按参数量自动计算学习率 |

## 安装

需要 Python >= 3.9 与 PyTorch。

```bash
pip install -r requirements.txt
```

## 快速开始

### 一键复现全部图表/数据/报告

脚本自包含、使用固定随机种子、仅需本地合成数据，无需下载任何模型：

```bash
python scripts/generate_outputs.py
```

生成内容位于 `outputs/`（charts + data + report + dashboard）。

### 包装任意 PyTorch 模型

```python
from modules import SpectralCognitionPlugin

model = YourModel()                    # 任意 PyTorch 模型
plugin = SpectralCognitionPlugin(model, N_max=8, gate_strength=0.3)

report = plugin.spectral_report(x)     # 逐层 Gamma 谱分析
plugin.enable_gate(0.3)                # 谱门控
out = model(x)
plugin.disable_gate()
```

更多用法见各模块 docstring 与 `scripts/*demo.py`。

## 目录结构

```
modules/         算法核心（11 个模块）
scripts/         一键复现/自检/演示/验证脚本
  generate_outputs.py   端到端生成 outputs（全量复现入口）
  test_suite.py / verify.py / feature_audit.py
  token_saver_demo.py / training_compression_demo.py
  validation/*.py       合成验证
  charts/*.py           制图
outputs/         图表(PNG) + 数据(JSON/CSV) + 报告 + dashboard
references/      论文摘要 + 几何规律实证
SKILL.md         完整使用说明
```

## 复现

所有 `outputs/` 结果由 `scripts/generate_outputs.py` 以固定种子生成，
可无外部依赖逐一复现并校验。

## 引用

如引用本工作，请引用论文：

《基于高维谱几何和Gegenbauer背景研究下的AI决策认知原理性研究》


## 轻量工具：Quick Gamma + Training Monitor

除了完整的 SPL 谱分析，`modules/` 提供两个轻量、无依赖的实用模块：

- **`quick_gamma.py`**：PCA 近似的 Gamma（`compute_gamma_pca`）+ 一键逐层报告（`gamma_report`）。
  ```python
  from modules import gamma_report
  rep = gamma_report(model, lambda: model(x))   # {层名: Gamma}
  ```
- **`training_monitor.py`**：几何感知训练调度器（`TrainingMonitor`）——崩溃预警 / 经济深度 / attn-MLP 分化，纯旁路、不触碰梯度：
  ```python
  from modules import monitor_from_model
  mon = monitor_from_model(model, lambda: model(x), collapse_ratio=0.5)
  _, a = mon.sample(step)   # a['collapse']['alert'], a['economic_depth']
  ```

两者均只做**观测与建议**（Gamma 是仪表盘非优化目标），且 PCA 版与完整 SPL 数值不等价，工程自检用 PCA、严谨对比用 SPL。

## 许可证

MIT（见 `LICENSE`）
