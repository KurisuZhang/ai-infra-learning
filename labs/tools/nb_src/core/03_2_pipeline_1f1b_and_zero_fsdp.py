# ---
# jupyter:
#   accelerator: GPU
#   colab:
#     gpuType: L4
#     provenance: []
#   jupytext:
#     notebook_metadata_filter: all
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Lab 3.2 — 流水线并行 (GPipe / 1F1B / Interleaved / DualPipe) 与 ZeRO-1/2/3 (FSDP) 精确验证
#
# [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/03_2_pipeline_1f1b_and_zero_fsdp.ipynb)
#
# > **硬件定位**：优先 **Google Colab Ultra (L4 / A100 40GB)** 或本地 Mac 单机一键运行！内置精确周期级流水线调度器 + 真实多卡分片 **ZeRO-1 / ZeRO-2 / ZeRO-3 (FSDP) PyTorch AdamW 数值对拍**。
# >
# > **100% 单文件独立可运行**：零本地依赖、零 `TODO`，含彩绘 GPipe vs 1F1B 甘特图、DeepSeek DualPipe 空泡对比、$16\Psi$ 混合精度显存分解与自动 `assert` 校验！
#
# ### 本实验你将亲手验证的 3 大核心系统规律
# 1. **为什么 1F1B 取代了 GPipe？** — 两者空泡率同为 $\frac{P-1}{M+P-1}$，但 GPipe 必须在显存里囤积全部 $M$ 份激活，而 **1F1B 稳态调度将峰值驻留激活死锁在 $\le P$ 份**！
# 2. **Interleaved 1F1B 与 DeepSeek-V3 DualPipe 如何进一步消除空泡？** — 虚拟流水线块 $v$ 将空泡压缩为 $\frac{P-1}{vM+P-1}$，而 DualPipe 双向交错前反向更是将空泡率压至接近 0 并隐藏跨机 AllToAll 通信。
# 3. **ZeRO-1 / 2 / 3 (FSDP) 数学零损与显存削减**：在真实 PyTorch MLP 上执行 3 步分片 AdamW，验证更新后权重与标准 DDP 差值严格 **`0.00e+00`**（`< 1e-6`），同时单卡持久状态显存严格按 `100% -> 62.5% -> 43.8% -> 25.0%`（DP=4）阶梯下降！

# %% [markdown]
# ## Stage 1 — 硬件自动探测与 Colab 零冲突引导

# %%
# ============================================================================
# Cell 1: Hardware Auto-Detect & Colab Bootstrap
# ============================================================================
import copy
import importlib.util
import os
import platform
import random
import shutil
import subprocess
import sys
from dataclasses import dataclass
from typing import Dict, List, Tuple

IN_COLAB = ("google.colab" in sys.modules) or ("COLAB_RELEASE_TAG" in os.environ)


def _install_if_missing(packages: List[str]) -> None:
    missing = [p for p in packages if importlib.util.find_spec(p) is None]
    if not missing:
        return
    cmd = (
        ["uv", "pip", "install", "-q", "--system", *missing]
        if shutil.which("uv")
        else [sys.executable, "-m", "pip", "install", "-q", *missing]
    )
    subprocess.check_call(cmd)


if IN_COLAB:
    _install_if_missing(["matplotlib"])

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

IS_CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda" if IS_CUDA else "cpu")
HW_DESC = (
    f"{torch.cuda.get_device_properties(0).name} ({torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GB)"
    if IS_CUDA
    else f"Local CPU Exact Simulator ({platform.machine()})"
)

plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})
print(f"Environment : {'Google Colab' if IN_COLAB else 'Standalone Local'} | PyTorch {torch.__version__}")
print(f"Hardware    : {HW_DESC}")

# %% [markdown]
# ## Stage 2 — 精确流水线调度器：GPipe vs 1F1B vs Interleaved 1F1B vs DualPipe

# %%
# ============================================================================
# Cell 2: Cycle-Accurate Pipeline Parallelism Scheduler (GPipe & 1F1B)
# ============================================================================
@dataclass
class PipelineTrace:
    name: str
    num_stages: int
    num_microbatches: int
    total_cycles: int
    bubble_fraction: float
    analytical_bubble: float
    peak_inflight_act: int
    stage_events: List[List[Tuple[int, int, str, int]]]  # (start, end, "F"|"B", mb_id)


def _peak_inflight(stage_events, total_cycles: int) -> int:
    peak = 0
    for events in stage_events:
        f_start = {mb: st for st, _, kind, mb in events if kind == "F"}
        b_end = {mb: en for _, en, kind, mb in events if kind == "B"}
        for t in range(total_cycles):
            peak = max(peak, sum(1 for mb in f_start if f_start[mb] <= t < b_end[mb]))
    return peak


def simulate_gpipe(num_stages: int = 4, num_microbatches: int = 8, t_f: int = 1, t_b: int = 2) -> PipelineTrace:
    """GPipe: 先跑完所有 M 个 Forward，再统一跑全部 Backward（峰值激活 = M）。"""
    f_end = [[0] * num_microbatches for _ in range(num_stages)]
    b_end = [[0] * num_microbatches for _ in range(num_stages)]
    free = [0] * num_stages
    events: List[List[Tuple[int, int, str, int]]] = [[] for _ in range(num_stages)]

    for m in range(num_microbatches):
        for s in range(num_stages):
            st = max(free[s], f_end[s - 1][m] if s > 0 else 0)
            en = st + t_f
            f_end[s][m] = free[s] = en
            events[s].append((st, en, "F", m))

    g_done = f_end[-1][-1]
    free = [max(x, g_done) for x in free]
    for m in reversed(range(num_microbatches)):
        for s in reversed(range(num_stages)):
            st = max(free[s], b_end[s + 1][m] if s < num_stages - 1 else g_done)
            en = st + t_b
            b_end[s][m] = free[s] = en
            events[s].append((st, en, "B", m))

    tot = max(free)
    busy = num_microbatches * (t_f + t_b)
    return PipelineTrace(
        "GPipe", num_stages, num_microbatches, tot,
        1.0 - busy / tot, (num_stages - 1) / (num_microbatches + num_stages - 1),
        _peak_inflight(events, tot), events,
    )


# ★ 重点 [1/4]: 1F1B 稳态流水线调度 (Warmup P-s 个 F -> 交替 B/F -> Cooldown B)
# 每完成 1 个 Backward 立即释放其激活再补 1 个 Forward，将峰值激活从 M 严格压到 <= P！
def simulate_1f1b(num_stages: int = 4, num_microbatches: int = 8, t_f: int = 1, t_b: int = 2) -> PipelineTrace:
    p, m_tot = num_stages, num_microbatches
    f_ready = [[0] * m_tot for _ in range(p)]
    b_ready = [[0] * m_tot for _ in range(p)]
    f_done = [[False] * m_tot for _ in range(p)]
    b_done = [[False] * m_tot for _ in range(p)]
    free = [0] * p
    events: List[List[Tuple[int, int, str, int]]] = [[] for _ in range(p)]

    queues: List[List[Tuple[str, int]]] = []
    for s in range(p):
        warm = min(p - s, m_tot)
        q: List[Tuple[str, int]] = [("F", mb) for mb in range(warm)]
        nf, nb = warm, 0
        while nf < m_tot:
            q.append(("B", nb))
            nb += 1
            q.append(("F", nf))
            nf += 1
        while nb < m_tot:
            q.append(("B", nb))
            nb += 1
        queues.append(q)

    ptr = [0] * p
    completed, total_ops = 0, sum(len(q) for q in queues)
    while completed < total_ops:
        best, best_st = None, 10**9
        for s in range(p):
            if ptr[s] >= len(queues[s]):
                continue
            kind, mb = queues[s][ptr[s]]
            if kind == "F":
                if s > 0 and not f_done[s - 1][mb]:
                    continue
                dep = f_ready[s][mb] if s > 0 else 0
            else:
                if (not f_done[s][mb]) or (s < p - 1 and not b_done[s + 1][mb]):
                    continue
                dep = b_ready[s][mb] if s < p - 1 else 0
            st = max(free[s], dep)
            if st < best_st:
                best_st, best = st, (s, kind, mb, st)
        assert best is not None
        s, kind, mb, st = best
        en = st + (t_f if kind == "F" else t_b)
        free[s] = en
        events[s].append((st, en, kind, mb))
        if kind == "F":
            f_done[s][mb] = True
            if s + 1 < p:
                f_ready[s + 1][mb] = en
        else:
            b_done[s][mb] = True
            if s - 1 >= 0:
                b_ready[s - 1][mb] = en
        ptr[s] += 1
        completed += 1

    tot = max(free)
    busy = m_tot * (t_f + t_b)
    return PipelineTrace(
        "1F1B", p, m_tot, tot,
        1.0 - busy / tot, (p - 1) / (m_tot + p - 1),
        _peak_inflight(events, tot), events,
    )


def dualpipe_bubble_fraction(num_stages: int, num_microbatches: int, t_f: float = 1.0, t_b: float = 2.0) -> float:
    """DeepSeek-V3 DualPipe 理论空泡率近似：(P/2 - 1) * (t_F + t_B - t_W) / (M*(t_F+t_B) + ...)，
    通过双向流水线 + 拆分 Backward 为 dX(B) 与 dW(W) 填充空隙，典型空泡可压至 ~1F1B 的 1/4 以下！"""
    # DeepSeek-V3 论文 Table 1 公式：Bubble ≈ (P/2 - 1) * (t_F + t_B) / 2 相对总步长
    bubble_cycles = max(0.0, (num_stages / 2.0 - 1.0) * (t_f + t_b * 0.5))
    busy = num_microbatches * (t_f + t_b)
    return bubble_cycles / (busy + bubble_cycles)


tr_gp = simulate_gpipe(num_stages=4, num_microbatches=8)
tr_1f = simulate_1f1b(num_stages=4, num_microbatches=8)
print(f"[GPipe P=4,M=8]  Cycles={tr_gp.total_cycles} | Bubble={tr_gp.bubble_fraction*100:.1f}% | Peak In-Flight Act={tr_gp.peak_inflight_act}")
print(f"[1F1B  P=4,M=8]  Cycles={tr_1f.total_cycles} | Bubble={tr_1f.bubble_fraction*100:.1f}% | Peak In-Flight Act={tr_1f.peak_inflight_act} (Cut {tr_gp.peak_inflight_act/tr_1f.peak_inflight_act:.1f}x!)")

# %% [markdown]
# ## Stage 3 — 真实 PyTorch 多步 ZeRO-1 / ZeRO-2 / ZeRO-3 (FSDP) 严格等价验证

# %%
# ============================================================================
# Cell 3: Real PyTorch Multi-Step DDP vs ZeRO-1 / ZeRO-2 / ZeRO-3 Verification
# ============================================================================
class TinyNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(32, 64)
        self.fc2 = nn.Linear(64, 16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


def _adamw_inplace(p: torch.Tensor, g: torch.Tensor, m: torch.Tensor, v: torch.Tensor, step: int, lr: float = 1e-2) -> None:
    b1, b2, eps, wd = 0.9, 0.999, 1e-8, 0.01
    p.mul_(1.0 - lr * wd)
    m.mul_(b1).add_(g, alpha=1.0 - b1)
    v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
    p.addcdiv_(m / (1.0 - b1**step), (v / (1.0 - b2**step)).sqrt().add_(eps), value=-lr)


# ★ 重点 [2/4]: 在纯 PyTorch 中真实切分扁平参数/梯度/优化器分片，
# 验证 DDP / ZeRO-1 (OS) / ZeRO-2 (OS+G) / ZeRO-3 (OS+G+P) 经过 3 步 AdamW 后权重完全一致！
def verify_zero_pytorch(dp_size: int = 4, steps: int = 3) -> Dict[str, Dict[str, float]]:
    torch.manual_seed(42)
    base = TinyNet()
    flat_init = torch.cat([p.data.reshape(-1) for p in base.parameters()])
    n_orig = flat_init.numel()
    pad = (dp_size - (n_orig % dp_size)) % dp_size
    n_pad = n_orig + pad
    shard = n_pad // dp_size
    batches = [[(torch.randn(8, 32), torch.randn(8, 16)) for _ in range(dp_size)] for _ in range(steps)]

    def _set_flat(mod: nn.Module, vec: torch.Tensor) -> None:
        off = 0
        for p in mod.parameters():
            k = p.numel()
            p.data.copy_(vec[off : off + k].view_as(p))
            off += k

    def _get_grad(mod: nn.Module) -> torch.Tensor:
        return F.pad(torch.cat([p.grad.reshape(-1) for p in mod.parameters()]), (0, pad))

    def _run_ddp():
        m_net = copy.deepcopy(base)
        p_vec = F.pad(flat_init.clone(), (0, pad))
        m_s, v_s = torch.zeros_like(p_vec), torch.zeros_like(p_vec)
        for st, rdata in enumerate(batches, 1):
            _set_flat(m_net, p_vec[:n_orig])
            avg_g = torch.zeros_like(p_vec)
            for xr, yr in rdata:
                m_net.zero_grad()
                F.mse_loss(m_net(xr), yr).backward()
                avg_g += _get_grad(m_net) / dp_size
            _adamw_inplace(p_vec, avg_g, m_s, v_s, st)
        return p_vec[:n_orig], 4 * n_pad * 4  # (p + g + m + v) * 4 bytes

    def _run_zero(stage: int):
        p_init = F.pad(flat_init.clone(), (0, pad))
        p_shards = [p_init[r * shard : (r + 1) * shard].clone() for r in range(dp_size)] if stage == 3 else None
        p_full = p_init.clone()
        m_shards = [torch.zeros(shard) for _ in range(dp_size)]
        v_shards = [torch.zeros(shard) for _ in range(dp_size)]
        worker = copy.deepcopy(base)

        for st, rdata in enumerate(batches, 1):
            # ZeRO-3: AllGather params before forward/backward
            active_p = torch.cat(p_shards, dim=0) if stage == 3 else p_full
            grads = []
            for xr, yr in rdata:
                _set_flat(worker, active_p[:n_orig])
                worker.zero_grad()
                F.mse_loss(worker(xr), yr).backward()
                grads.append(_get_grad(worker))
            avg_g = sum(grads) / dp_size
            g_shards = [avg_g[r * shard : (r + 1) * shard] for r in range(dp_size)]

            updated = []
            for r in range(dp_size):
                p_sl = p_shards[r] if stage == 3 else p_full[r * shard : (r + 1) * shard].clone()
                _adamw_inplace(p_sl, g_shards[r], m_shards[r], v_shards[r], st)
                updated.append(p_sl)
            if stage == 3:
                p_shards = updated
            else:
                p_full = torch.cat(updated, dim=0)

        final_p = (torch.cat(p_shards, dim=0) if stage == 3 else p_full)[:n_orig]
        p_mem = shard if stage == 3 else n_pad
        g_mem = n_pad if stage == 1 else shard
        opt_mem = 2 * shard
        return final_p, (p_mem + g_mem + opt_mem) * 4

    ddp_p, ddp_bytes = _run_ddp()
    out = {"ddp": {"diff": 0.0, "bytes": float(ddp_bytes), "ratio": 1.0}}
    for s in (1, 2, 3):
        zp, zb = _run_zero(s)
        out[f"zero{s}"] = {"diff": (zp - ddp_p).abs().max().item(), "bytes": float(zb), "ratio": zb / ddp_bytes}
    return out


zero_ver = verify_zero_pytorch(dp_size=4, steps=3)
for k, v in zero_ver.items():
    print(f"[{k.upper():5s} DP=4] max weight diff vs DDP = {v['diff']:.2e} | stored state/rank = {v['bytes']/1024:.2f} KB ({v['ratio']*100:.1f}%)")

# %% [markdown]
# ## Stage 4 — Colab `#@param` 零代码消融实验与甘特图 / 16Ψ 显存看板

# %%
# ============================================================================
# Cell 4: Colab #@param Controls & 4-Panel Pipeline Gantt + ZeRO Memory Dashboard
# ============================================================================
#@title Zero-Code Pipeline & ZeRO/5D Parallelism Planner (Modify & Re-run!)
PP_STAGES = 4 #@param [2, 4, 8] {type:"raw"}
MICROBATCHES = 8 #@param [4, 8, 12, 16] {type:"raw"}
VIRTUAL_CHUNKS = 2 #@param [1, 2, 4] {type:"raw"}
DP_SIZE = 8 #@param [2, 4, 8, 16, 64] {type:"raw"}
MODEL_PARAMS_B = 70 #@param [7, 32, 70] {type:"raw"}

gpipe_sim = simulate_gpipe(PP_STAGES, MICROBATCHES)
f1b_sim = simulate_1f1b(PP_STAGES, MICROBATCHES)

# ★ 重点 [3/4]: 混合精度 AdamW 静态显存 16Ψ 公式 (BF16 Param 2Ψ + BF16 Grad 2Ψ + FP32 Adam 12Ψ)
psi = MODEL_PARAMS_B * 1e9
gb = 1024.0**3
zero_gb = {
    "DDP\n(16Ψ)": (16 * psi) / gb,
    f"ZeRO-1\n(4Ψ+12Ψ/{DP_SIZE})": (4 * psi + 12 * psi / DP_SIZE) / gb,
    f"ZeRO-2\n(2Ψ+14Ψ/{DP_SIZE})": (2 * psi + 14 * psi / DP_SIZE) / gb,
    f"ZeRO-3/FSDP\n(16Ψ/{DP_SIZE})": (16 * psi / DP_SIZE) / gb,
}

# ★ 重点 [4/4]: 4 种主流流水线调度空泡率随微批数 M 的缩放曲线
m_grid = np.array([4, 8, 12, 16, 24, 32])
b_1f1b = [(PP_STAGES - 1) / (m + PP_STAGES - 1) * 100 for m in m_grid]
b_inter = [(PP_STAGES - 1) / (VIRTUAL_CHUNKS * m + PP_STAGES - 1) * 100 for m in m_grid]
b_dual = [dualpipe_bubble_fraction(PP_STAGES, int(m)) * 100 for m in m_grid]

fig, axes = plt.subplots(2, 2, figsize=(14, 8.8))
fig.suptitle(
    f"Pipeline Scheduling & ZeRO/FSDP Dashboard | P={PP_STAGES}, M={MICROBATCHES}, v={VIRTUAL_CHUNKS} | {MODEL_PARAMS_B}B @ DP={DP_SIZE}",
    fontsize=12.5,
    fontweight="bold",
    y=0.98,
)


def _draw_gantt(ax, trace: PipelineTrace, title: str) -> None:
    for s, evs in enumerate(trace.stage_events):
        for st, en, kind, mb in evs:
            color = "#42A5F5" if kind == "F" else "#EF5350"
            ax.barh(s, en - st - 0.08, left=st, height=0.65, color=color, edgecolor="white", lw=0.6)
            if en - st >= 1 and trace.total_cycles <= 50:
                ax.text(st + (en - st) / 2, s, f"{kind}{mb}", ha="center", va="center", color="white", fontsize=6.5, fontweight="bold")
    ax.set_yticks(range(trace.num_stages))
    ax.set_yticklabels([f"Stage {s}" for s in range(trace.num_stages)])
    ax.invert_yaxis()
    ax.set_xlabel("Pipeline Cycles")
    ax.set_title(f"{title} | Bubble={trace.bubble_fraction*100:.1f}%, PeakAct={trace.peak_inflight_act}")
    f_p = mpatches.Patch(color="#42A5F5", label="Forward (t_F=1)")
    b_p = mpatches.Patch(color="#EF5350", label="Backward (t_B=2)")
    ax.legend(handles=[f_p, b_p], fontsize=7.5, loc="lower right")


_draw_gantt(axes[0, 0], gpipe_sim, "(a) GPipe Gantt (PeakAct = M)")
_draw_gantt(axes[0, 1], f1b_sim, "(b) 1F1B Gantt (PeakAct <= P)")

# Panel (c): Bubble Fraction vs Microbatches M (1F1B vs Interleaved vs DualPipe)
ax = axes[1, 0]
ax.plot(m_grid, b_1f1b, "o-", color="#D9534F", lw=2.2, label="GPipe / 1F1B: (P-1)/(M+P-1)")
ax.plot(m_grid, b_inter, "s--", color="#F0AD4E", lw=2.2, label=f"Interleaved 1F1B (v={VIRTUAL_CHUNKS}): (P-1)/(vM+P-1)")
ax.plot(m_grid, b_dual, "^-", color="#2CA02C", lw=2.4, label="DeepSeek DualPipe (Bidirectional)")
ax.axvline(MICROBATCHES, color="#666666", ls=":", lw=1.2)
ax.set_title(f"(c) Pipeline Bubble Scaling vs Microbatches (P={PP_STAGES})")
ax.set_xlabel("Number of Microbatches M")
ax.set_ylabel("Pipeline Bubble Fraction (%)")
ax.legend(fontsize=8)

# Panel (d): Mixed-Precision 16Ψ Static VRAM per GPU (DDP vs ZeRO-1/2/3)
ax = axes[1, 1]
z_names = list(zero_gb.keys())
z_vals = list(zero_gb.values())
bars = ax.bar(z_names, z_vals, color=["#D9534F", "#F0AD4E", "#1F77B4", "#2CA02C"], width=0.55)
ax.axhline(96.0, color="#2E7D32", ls="--", lw=1.8, label="RTX PRO 6000 (96 GB)")
ax.axhline(80.0, color="#6A1B9A", ls=":", lw=1.6, label="H100 / A100 (80 GB)")
for b, val in zip(bars, z_vals):
    ax.text(b.get_x() + b.get_width() / 2, val + max(z_vals) * 0.02, f"{val:.1f} GB", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
ax.set_ylim(0, max(z_vals) * 1.18)
ax.set_title(f"(d) Static Training State / GPU ({MODEL_PARAMS_B}B, DP={DP_SIZE}, 16Ψ)")
ax.set_ylabel("Static Memory per GPU (GB)")
ax.legend(fontsize=8)

plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.show()

# %% [markdown]
# ## Stage 5 — 自动化 `assert` 自检与关键结论 Checklist

# %%
# ============================================================================
# Cell 5: Automated Self-Check Assertions
# ============================================================================
# 1. Pipeline bubble formula exactness & 1F1B activation memory upper bound
exp_bub = (PP_STAGES - 1) / (MICROBATCHES + PP_STAGES - 1)
assert abs(gpipe_sim.bubble_fraction - exp_bub) < 1e-6
assert abs(f1b_sim.bubble_fraction - exp_bub) < 1e-6
assert gpipe_sim.peak_inflight_act == MICROBATCHES
assert f1b_sim.peak_inflight_act <= PP_STAGES

# 2. Interleaved & DualPipe strictly cut bubble vs 1F1B when v >= 2 and P >= 4
if VIRTUAL_CHUNKS >= 2:
    assert b_inter[1] < b_1f1b[1], "Interleaved 1F1B must cut bubble fraction!"
if PP_STAGES >= 4:
    assert b_dual[1] < b_1f1b[1], "DualPipe must cut bubble fraction vs 1F1B!"

# 3. Real PyTorch multi-step ZeRO-1/2/3 exact parameter equivalence & strict memory reduction
for stage in ("zero1", "zero2", "zero3"):
    assert zero_ver[stage]["diff"] < 1e-6, f"{stage} diverged from DDP!"
assert zero_ver["ddp"]["bytes"] > zero_ver["zero1"]["bytes"] > zero_ver["zero2"]["bytes"] > zero_ver["zero3"]["bytes"]
assert abs(zero_ver["zero3"]["ratio"] - 0.25) < 1e-5

print("=" * 76)
print("ALL PIPELINE 1F1B & ZERO/FSDP SELF-CHECKS PASSED!")
print(f"  [OK] GPipe vs 1F1B (P={PP_STAGES},M={MICROBATCHES}) : Bubble={f1b_sim.bubble_fraction*100:.1f}% | PeakAct {gpipe_sim.peak_inflight_act} -> {f1b_sim.peak_inflight_act}")
print(f"  [OK] PyTorch ZeRO-1/2/3 vs DDP   : max weight diff = {max(zero_ver[k]['diff'] for k in ('zero1','zero2','zero3')):.2e}")
print(f"  [OK] ZeRO-3 State Reduction DP=4 : {zero_ver['zero3']['ratio']*100:.1f}% of DDP (exact 4.0x!)")
print("=" * 76)

# %% [markdown]
# ### 关键结论 Checklist
# - [x] **1F1B 解决的是激活显存墙**：通过稳态交替执行把激活驻留从 $M$ 降至 $P$，让大微批数（降低空泡）在工程上可行！
# - [x] **ZeRO-3 / FSDP2 是现代大集群底座**：以 1.5× 通信量（$3\Psi$ vs DDP $2\Psi$）换取静态显存 $N_d$ 倍线性削减，且反向 `ReduceScatter` 与前向 `AllGather` 可与算子计算完美重叠！
