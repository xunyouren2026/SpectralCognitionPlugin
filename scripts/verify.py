"""
谱认知增强插件 - 安装验证脚本
==============================
运行：python scripts/verify.py
验证所有模块可导入且核心功能正常。
"""

import os
import sys

# 确保能导入 modules 包（无论从哪个目录运行）
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F

from modules import (
    gegenbauer,
    gegenbauer_basis,
    SPL,
    SpectralGate,
    SpectralGateLayer,
    spectral_regularization_loss,
    SpectralMemory,
    SpectralCognitionPlugin,
    spectral_token_importance,
    SpectralTokenPruner,
    SpectralKVCache,
    SpectralContextCompressor,
    count_parameters,
    kpz_lr_for,
    KPZScheduler,
    spectral_rank_analysis,
    spectral_prune,
    spectral_compress,
    finetune,
)

PASS = 0
FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [PASS] {name} {detail}")
    else:
        FAIL += 1
        print(f"  [FAIL] {name} {detail}")


def main():
    print("=" * 60)
    print("谱认知增强插件 - 验证脚本")
    print("=" * 60)

    # ------------------------------------------------------------------
    # 1. Gegenbauer 谱基
    # ------------------------------------------------------------------
    print("\n[1] Gegenbauer 谱基")
    x = torch.linspace(-1, 1, 100)
    c0 = gegenbauer(0, 1.5, x)
    c1 = gegenbauer(1, 1.5, x)
    c2 = gegenbauer(2, 1.5, x)
    check("C_0=1", torch.allclose(c0, torch.ones_like(x)))
    check("C_1=2αx", torch.allclose(c1, 3.0 * x))
    basis = gegenbauer_basis(4, 1.5, x)
    check("basis 形状", basis.shape == (5, 100))

    # ------------------------------------------------------------------
    # 2. SPL 谱分析
    # ------------------------------------------------------------------
    print("\n[2] SPL 谱分析")
    torch.manual_seed(0)
    H = torch.randn(200, 64)
    spl = SPL(d=64, N_max=8)
    E, Gamma, N_eff = spl.analyze(H)
    check("能量分布归一化", abs(float(E.sum()) - 1.0) < 1e-4)
    check("Gamma 在 [0,1]", 0.0 <= Gamma <= 1.0)
    check("N_eff 非负", N_eff >= 0)
    R = spl.spectral_readability(E)
    check("可读性非负", R >= 0.0)

    # ------------------------------------------------------------------
    # 3. 谱门控
    # ------------------------------------------------------------------
    print("\n[3] 谱门控")
    gate = SpectralGate(64, strength=1.0)
    H_gated = gate(H)
    check("门控形状不变", H_gated.shape == H.shape)
    check("门控有实际效果", not torch.allclose(H_gated, H))
    gate0 = SpectralGate(64, strength=0.0)
    check("strength=0 无操作", torch.allclose(gate0(H), H))

    # ------------------------------------------------------------------
    # 4. 谱正则化
    # ------------------------------------------------------------------
    print("\n[4] 谱正则化")
    loss = spectral_regularization_loss(H, gate, lambda_reg=0.1)
    check("正则损失为标量", loss.dim() == 0)
    check("正则损失非负", float(loss) >= 0.0)

    # ------------------------------------------------------------------
    # 5. 谱记忆
    # ------------------------------------------------------------------
    print("\n[5] 谱记忆")
    mem = SpectralMemory()
    for i in range(10):
        mem.store(f"key{i}", E, Gamma, N_eff)
    hits = mem.retrieve(E, top_k=3)
    check("存储 10 条", len(mem.fingerprints) == 10)
    check("检索 top-3", len(hits) == 3)

    # ------------------------------------------------------------------
    # 6. 插件主类（包装模型）
    # ------------------------------------------------------------------
    print("\n[6] 插件主类")

    class SmallMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.input = nn.Linear(2, 64)
            self.blocks = nn.ModuleList()
            for _ in range(2):
                self.blocks.append(
                    nn.Sequential(nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 64))
                )
            self.head = nn.Linear(64, 2)

        def forward(self, x):
            h = F.gelu(self.input(x))
            for b in self.blocks:
                h = h + b(h)
            return self.head(h)

    model = SmallMLP()
    plugin = SpectralCognitionPlugin(model, N_max=8, gate_strength=0.3)
    X = torch.randn(50, 2)
    results = plugin.analyze(X, store_memory=True)
    check("分析返回各层结果", len(results) > 0)
    gammas = [g for _, g, _ in results.values()]
    check("Gamma 均值 > 0.9", sum(gammas) / len(gammas) > 0.9)
    plugin.enable_gate(strength=0.3)
    out = model(X)
    check("门控推理正常", out.shape == (50, 2))
    plugin.disable_gate()
    plugin.close()

    # ------------------------------------------------------------------
    # 7. 节省 Token 模块
    # ------------------------------------------------------------------
    print("\n[7] 节省 Token 模块")
    torch.manual_seed(1)
    # 合成序列：30 个"核心"token（双簇结构）+ 70 个"噪声"token
    core = torch.cat(
        [
            torch.randn(15, 64) * 0.5 + torch.tensor([3.0] * 64),
            torch.randn(15, 64) * 0.5 - torch.tensor([3.0] * 64),
        ],
        dim=0,
    )
    noise = torch.randn(70, 64) * 3.0
    H_seq = torch.cat([core, noise], dim=0)  # (100, 64)

    # 7.1 谱重要性
    scores = spectral_token_importance(H_seq)
    check("重要性分数形状", scores.shape == (100,))
    core_mean = float(scores[:30].mean())
    noise_mean = float(scores[30:].mean())
    check("核心 token 重要性更高", core_mean > noise_mean,
          f"(core={core_mean:.3f} vs noise={noise_mean:.3f})")

    # 7.2 剪枝
    pruner = SpectralTokenPruner(keep_ratio=0.5)
    keep_idx, scores2, stats = pruner.prune(H_seq)
    kept_core = int((keep_idx < 30).sum())
    check("剪枝保留 50%", stats["kept_tokens"] == 50)
    check("核心 token 保留率高", kept_core >= 25,
          f"(保留 {kept_core}/30 个核心)")

    # 7.3 KV 缓存
    cache = SpectralKVCache(max_cache_size=64, sink_size=4, recent_size=16,
                            keep_ratio=0.5)
    k = torch.randn(1, 4, 100, 32)
    v = torch.randn(1, 4, 100, 32)
    k_out, v_out, stats = cache.update(k, v)
    check("KV 缓存压缩", k_out.shape[2] <= 64,
          f"(100 -> {k_out.shape[2]})")
    check("压缩率 > 1", stats["compression_ratio"] > 1.0)

    # 7.4 上下文压缩
    compressor = SpectralContextCompressor(keep_ratio=0.5)
    H_comp, keep_idx3, stats = compressor.compress(H_seq)
    check("上下文压缩形状", H_comp.shape == (50, 64))
    check("压缩率 2x", abs(stats["compression_ratio"] - 2.0) < 1e-6)

    # ------------------------------------------------------------------
    # 8. KPZ 学习率调度器
    # ------------------------------------------------------------------
    print("\n[8] KPZ 学习率调度器")

    class SmallNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(8, 32)
            self.fc2 = nn.Linear(32, 16)
            self.fc3 = nn.Linear(16, 2)

        def forward(self, x):
            return self.fc3(F.gelu(self.fc2(F.gelu(self.fc1(x)))))

    net = SmallNet()
    N = count_parameters(net)
    check("参数量统计", N > 0, f"(N={N})")
    base_lr = 0.01
    kpz = kpz_lr_for(net, base_lr)
    expected = base_lr * (N ** (-2.0 / 3.0))
    check("KPZ 标度律公式", abs(kpz - expected) < 1e-12,
          f"(eta={kpz:.3e})")

    opt = torch.optim.Adam(net.parameters(), lr=base_lr)
    sched = KPZScheduler(opt, net, base_lr=base_lr, warmup_steps=10)
    check("稳态 LR = kpz_lr", abs(sched.get_kpz_lr() - kpz) < 1e-12)
    # warmup 阶段 LR 递增
    lrs = []
    for _ in range(20):
        opt.step()
        sched.step()
        lrs.append(opt.param_groups[0]["lr"])
    check("warmup 递增", lrs[1] > lrs[0])
    check("warmup 后稳定", abs(lrs[-1] - kpz) < 1e-12,
          f"(lr={lrs[-1]:.3e})")

    # KPZ 调度器能训练模型
    torch.manual_seed(0)
    X = torch.randn(200, 8)
    y = (X[:, 0] + X[:, 1] > 0).long()
    net2 = SmallNet()
    opt2 = torch.optim.Adam(net2.parameters(), lr=base_lr)
    sched2 = KPZScheduler(opt2, net2, base_lr=base_lr, warmup_steps=20)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(100):
        opt2.zero_grad()
        out = net2(X)
        loss = loss_fn(out, y)
        loss.backward()
        opt2.step()
        sched2.step()
    acc = (net2(X).argmax(1) == y).float().mean().item()
    check("KPZ 训练收敛", acc > 0.8, f"(acc={acc:.3f})")

    # ------------------------------------------------------------------
    # 9. 谱剪枝（SVD 压缩）
    # ------------------------------------------------------------------
    print("\n[9] 谱剪枝（SVD 压缩）")
    torch.manual_seed(0)
    net3 = SmallNet()
    opt3 = torch.optim.Adam(net3.parameters(), lr=1e-2)
    for _ in range(200):
        opt3.zero_grad()
        out = net3(X)
        loss = loss_fn(out, y)
        loss.backward()
        opt3.step()
    acc_before = (net3(X).argmax(1) == y).float().mean().item()

    # 谱分析
    analysis = spectral_rank_analysis(net3)
    check("谱分析返回各层", len(analysis) == 3)
    check("有效秩 <= 维度", all(
        a["effective_rank_90"] <= min(a["shape"]) for a in analysis))

    # 置零剪枝
    net_p, pstats = spectral_prune(net3, prune_ratio=0.7)
    acc_pruned = (net_p(X).argmax(1) == y).float().mean().item()
    check("置零剪枝精度保持", acc_pruned >= acc_before - 0.05,
          f"(before={acc_before:.3f} after={acc_pruned:.3f})")

    # 低秩压缩（真正减少参数量）
    net4 = SmallNet()
    opt4 = torch.optim.Adam(net4.parameters(), lr=1e-2)
    for _ in range(200):
        opt4.zero_grad()
        out = net4(X)
        loss = loss_fn(out, y)
        loss.backward()
        opt4.step()
    acc_before4 = (net4(X).argmax(1) == y).float().mean().item()
    orig_params = count_parameters(net4)
    net_c, cstats = spectral_compress(net4, prune_ratio=0.7)
    new_params = count_parameters(net_c)
    check("低秩压缩减少参数", new_params < orig_params,
          f"({orig_params} -> {new_params})")
    acc_compressed = (net_c(X).argmax(1) == y).float().mean().item()
    check("低秩压缩精度保持", acc_compressed >= acc_before4 - 0.05,
          f"(before={acc_before4:.3f} after={acc_compressed:.3f})")

    # 微调恢复
    batches = [(X, y)] * 5
    net_c = finetune(net_c, batches, steps=5, lr=1e-4)
    acc_ft = (net_c(X).argmax(1) == y).float().mean().item()
    check("微调后精度", acc_ft >= acc_compressed - 0.01,
          f"(after_ft={acc_ft:.3f})")

    # ------------------------------------------------------------------
    # 汇总
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print(f"验证结果: {PASS} 通过, {FAIL} 失败")
    if FAIL == 0:
        print("所有模块验证通过！")
    else:
        print("存在失败项，请检查。")
    print("=" * 60)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
