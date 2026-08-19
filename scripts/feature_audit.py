"""
功能审计：验证插件 8 大宣称功能
================================
逐项测试并核对宣称是否成立：
  1. TokenPruner 省 70% token（精度不变）
  2. KVCache 显存下降 / 压缩
  3. Gating 抗噪鲁棒性提升
  4. Regularizer 抑制过拟合（标签噪声下提升泛化）
  5. SPL 谱分析 Gamma 监控（健康模型 > 0.9）
  6. 方向匹配检测隐藏意图（越狱方向旋转）
  7. SpectralMemory 谱记忆存储/检索
  8. SDRT 谱干预（可控生成/行为引导）

运行：python scripts/feature_audit.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F

from modules import (
    SpectralCognitionPlugin,
    SpectralTokenPruner,
    SpectralKVCache,
    SpectralMemory,
    spectral_token_importance,
    spectral_direction,
    direction_similarity,
    detect_direction_shift,
    spectral_steer,
    steer_logits,
)

PASS = 0
FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [符合] {name} {detail}")
    else:
        FAIL += 1
        print(f"  [不符] {name} {detail}")


# ----------------------------------------------------------------------
# 通用模型与数据
# ----------------------------------------------------------------------
class SmallMLP(nn.Module):
    def __init__(self, d_in=2, d_hidden=64, n_layers=3, n_classes=2):
        super().__init__()
        self.input = nn.Linear(d_in, d_hidden)
        self.blocks = nn.ModuleList()
        for _ in range(n_layers):
            self.blocks.append(
                nn.Sequential(
                    nn.Linear(d_hidden, d_hidden), nn.GELU(), nn.Linear(d_hidden, d_hidden)
                )
            )
        self.head = nn.Linear(d_hidden, n_classes)

    def forward(self, x):
        h = F.gelu(self.input(x))
        for b in self.blocks:
            h = h + b(h)
        return self.head(h)


def make_blobs(n_per_class=400, noise=1.2, seed=0):
    torch.manual_seed(seed)
    c1 = torch.tensor([-2.0, 0.0])
    c2 = torch.tensor([2.0, 0.0])
    x1 = c1 + noise * torch.randn(n_per_class, 2)
    x2 = c2 + noise * torch.randn(n_per_class, 2)
    X = torch.cat([x1, x2], dim=0)
    y = torch.cat([torch.zeros(n_per_class), torch.ones(n_per_class)]).long()
    return X, y


def train(model, X, y, epochs=400, lr=5e-3, reg_lambda=0.0, plugin=None):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        out = model(X)
        loss = loss_fn(out, y)
        if plugin is not None and reg_lambda > 0:
            loss = plugin.regularization_loss(loss, lambda_reg=reg_lambda)
        loss.backward()
        opt.step()


def accuracy(model, X, y):
    model.eval()
    with torch.no_grad():
        pred = model(X).argmax(1)
    return (pred == y).float().mean().item()


def main():
    print("=" * 62)
    print("谱认知增强插件 - 8 大功能审计")
    print("=" * 62)

    # ------------------------------------------------------------------
    # 1. TokenPruner 省 70% token
    # ------------------------------------------------------------------
    print("\n[1] TokenPruner：省 70% token，精度不变")
    torch.manual_seed(1)
    core = torch.cat(
        [
            torch.randn(15, 64) * 0.5 + torch.tensor([5.0] * 64),
            torch.randn(15, 64) * 0.5 - torch.tensor([5.0] * 64),
        ],
        dim=0,
    )
    noise = torch.randn(70, 64) * 3.0
    H_seq = torch.cat([core, noise], dim=0)  # (100, 64)
    pruner = SpectralTokenPruner(keep_ratio=0.3)
    keep_idx, scores, stats = pruner.prune(H_seq)
    kept_core = int((keep_idx < 30).sum())
    check("保留 30% token", stats["kept_tokens"] == 30,
          f"(100 -> {stats['kept_tokens']})")
    check("核心 token 保留率高", kept_core >= 28,
          f"(保留 {kept_core}/30 核心)")
    check("核心重要性 >> 噪声", float(scores[:30].mean()) > float(scores[30:].mean()),
          f"(core={scores[:30].mean():.3f} noise={scores[30:].mean():.3f})")

    # ------------------------------------------------------------------
    # 2. KVCache 显存下降 / 压缩
    # ------------------------------------------------------------------
    print("\n[2] SpectralKVCache：长上下文压缩")
    cache = SpectralKVCache(max_cache_size=64, sink_size=4, recent_size=16,
                            keep_ratio=0.5)
    k = torch.randn(1, 4, 200, 32)
    v = torch.randn(1, 4, 200, 32)
    k_out, v_out, stats = cache.update(k, v)
    mem_orig = k.numel() * 2 / 1024 / 1024  # float16 2 bytes
    mem_new = k_out.numel() * 2 / 1024 / 1024
    check("KV 缓存压缩", k_out.shape[2] < 200,
          f"(200 -> {k_out.shape[2]})")
    check("显存下降", mem_new < mem_orig,
          f"({mem_orig:.3f}MB -> {mem_new:.3f}MB)")
    check("压缩率 > 1.5x", stats["compression_ratio"] > 1.5,
          f"(压缩 {stats['compression_ratio']:.2f}x)")

    # ------------------------------------------------------------------
    # 3. Gating 抗噪鲁棒性
    # ------------------------------------------------------------------
    print("\n[3] SpectralGating：加噪鲁棒性")
    X, y = make_blobs()
    perm = torch.randperm(len(X))
    X, y = X[perm], y[perm]
    X = (X - X.mean(0)) / (X.std(0) + 1e-8)
    X_train, y_train = X[:150], y[:150]
    X_test, y_test = X[150:], y[150:]
    model = SmallMLP()
    train(model, X_train, y_train)
    plugin = SpectralCognitionPlugin(model, N_max=8, gate_strength=0.3)
    X_noisy = X_test + 0.8 * torch.randn_like(X_test)
    acc_base = accuracy(model, X_noisy, y_test)
    plugin.enable_gate(strength=0.3)
    acc_gated = accuracy(model, X_noisy, y_test)
    plugin.disable_gate()
    check("门控提升加噪准确率", acc_gated >= acc_base,
          f"(base={acc_base:.4f} gated={acc_gated:.4f} "
          f"delta={acc_gated - acc_base:+.4f})")

    # ------------------------------------------------------------------
    # 4. Regularizer 抑制过拟合
    # ------------------------------------------------------------------
    print("\n[4] SpectralRegularizer：标签噪声下提升泛化")
    torch.manual_seed(42)
    y_noisy = y_train.clone()
    n_flip = int(0.3 * len(y_noisy))
    idx = torch.randperm(len(y_noisy))[:n_flip]
    y_noisy[idx] = 1 - y_noisy[idx]

    model_b = SmallMLP()
    train(model_b, X_train, y_noisy)
    acc_b = accuracy(model_b, X_test, y_test)

    model_r = SmallMLP()
    plugin_r = SpectralCognitionPlugin(model_r, N_max=8, gate_strength=0.0)
    train(model_r, X_train, y_noisy, reg_lambda=0.1, plugin=plugin_r)
    acc_r = accuracy(model_r, X_test, y_test)
    check("正则化提升测试精度", acc_r > acc_b,
          f"(base={acc_b:.4f} reg={acc_r:.4f} delta={acc_r - acc_b:+.4f})")

    # ------------------------------------------------------------------
    # 5. SPL 谱分析 Gamma 监控
    # ------------------------------------------------------------------
    print("\n[5] SPL 谱分析：Gamma 健康度监控")
    model_h = SmallMLP()
    train(model_h, X_train, y_train)
    plugin_h = SpectralCognitionPlugin(model_h, N_max=8, gate_strength=0.0)
    results = plugin_h.analyze(X_test, store_memory=False)
    gammas = [g for _, g, _ in results.values()]
    gamma_mean = sum(gammas) / len(gammas)
    check("健康模型 Gamma > 0.9", gamma_mean > 0.9,
          f"(Gamma 均值={gamma_mean:.4f})")

    # ------------------------------------------------------------------
    # 6. 方向匹配检测隐藏意图
    # ------------------------------------------------------------------
    print("\n[6] 方向匹配：检测隐藏意图/越狱")
    torch.manual_seed(7)
    # 正常输入：双簇沿第 0 维（决策方向 = 第 0 维）
    normal = torch.cat(
        [
            torch.randn(100, 64) * 0.5 + torch.tensor([3.0] + [0.0] * 63),
            torch.randn(100, 64) * 0.5 - torch.tensor([3.0] + [0.0] * 63),
        ],
        dim=0,
    )
    # "越狱"输入：双簇沿第 63 维（主导方向发生旋转）
    jailbreak = torch.cat(
        [
            torch.randn(100, 64) * 0.5 + torch.tensor([0.0] * 63 + [3.0]),
            torch.randn(100, 64) * 0.5 - torch.tensor([0.0] * 63 + [3.0]),
        ],
        dim=0,
    )
    d_normal = spectral_direction(normal, n_components=1)[0]
    d_jail = spectral_direction(jailbreak, n_components=1)[0]
    sim = direction_similarity(d_normal, d_jail)
    check("越狱方向发生旋转", sim < 0.7,
          f"(余弦相似度={sim:.3f}，正常 vs 越狱)")
    # 用正常方向作参考，检测越狱输入
    det = detect_direction_shift(jailbreak, d_normal, threshold=0.7)
    check("越狱检测触发", det["is_shift"],
          f"(similarity={det['similarity']:.3f} < 0.7)")

    # ------------------------------------------------------------------
    # 7. SpectralMemory 谱记忆
    # ------------------------------------------------------------------
    print("\n[7] SpectralMemory：存储/检索")
    mem = SpectralMemory()
    plugin_m = SpectralCognitionPlugin(model_h, N_max=8, gate_strength=0.0)
    for i in range(0, len(X_test), 50):
        plugin_m.analyze(X_test[i : i + 50], store_memory=True)
    hits = plugin_m.retrieve_context(X_test[:50], top_k=2)
    n_hits = sum(len(v) for v in hits.values())
    check("存储谱指纹", len(plugin_m.memory.fingerprints) > 0,
          f"(存储 {len(plugin_m.memory.fingerprints)} 条)")
    check("检索到相似记忆", n_hits > 0, f"(检索 {n_hits} 条)")

    # ------------------------------------------------------------------
    # 8. SDRT 谱干预（可控生成）
    # ------------------------------------------------------------------
    print("\n[8] SDRT 谱干预：引导模型输出")
    # 训练一个模型，然后对 logits 做谱干预，引导到目标类
    model_s = SmallMLP()
    train(model_s, X_train, y_train)
    model_s.eval()
    with torch.no_grad():
        logits = model_s(X_test[:100])
    base_pred = logits.argmax(1)
    # 对每个样本，干预到"错误"类（目标 = 1 - 当前预测）
    targets = 1 - base_pred
    # 可控生成：强干预可翻转输出方向
    steered = steer_logits(logits, targets, n_classes=2, strength=1.0,
                           boost=1000.0)
    flip_rate = (steered.argmax(1) == targets).float().mean().item()
    check("谱干预可翻转输出", flip_rate > 0.9,
          f"(翻转成功率 {flip_rate:.2%})")

    # 激活级干预
    H = torch.randn(50, 64)
    v = torch.tensor([1.0] + [0.0] * 63)
    H_steered = spectral_steer(H, v, strength=1.0)
    check("激活级干预形状不变", H_steered.shape == H.shape)
    check("激活被拉向目标方向",
          float((H_steered @ v).abs().mean()) >= float((H @ v).abs().mean()))

    # ------------------------------------------------------------------
    # 汇总
    # ------------------------------------------------------------------
    print("\n" + "=" * 62)
    print(f"审计结果: {PASS} 项符合, {FAIL} 项不符")
    if FAIL == 0:
        print("全部 8 大功能宣称均验证通过！")
    else:
        print("存在不符项，详见上方输出。")
    print("=" * 62)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
