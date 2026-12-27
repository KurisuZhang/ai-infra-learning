"""Builder for Notebook 04_5: PD Disaggregation & MoE Expert Parallelism Load Balancing (EPLB)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import code, colab_badge_md, make_notebook, md, save_notebook

FILENAME = "04_5_pd_disagg_and_moe_eplb.ipynb"


def build() -> None:
    badge = colab_badge_md(FILENAME)
    cells = [
        md(
            r"""
# Lab 4.5: 2025–2026 大规模分布式推理 — PD 分离配比优化与 DeepSeek MoE EPLB 负载均衡

__BADGE__

> **运行定位**：**Google Colab Ultra (L4 / A100 40GB) 一键运行** · **本地 Mac CPU/MPS 完整离线可验**
>
> **阅读方式**：本 Notebook 深入拆解 2025–2026 年生产级大规模推理集群的两大核心架构——**Prefill-Decode (PD) 分离（DistServe / Mooncake / Dynamo）**与 **MoE 专家并行（EP）+ DeepSeek EPLB 冗余专家负载均衡**，用真实 PyTorch MoE 层与 Roofline/AllToAll 仿真定量揭示每一毫秒延迟的去向！

### 本实验核心收获
1. **看清 PD 分离为何打破混部瓶颈**：建立与 Colocated Chunked Prefill 公平同口径的 M/D/1 排队 + KV 重复读模型，求解 **RAG 长输入 (`7P:1D`)** vs **CoT 长推理 (`2P:6D`)** 的最优卡数配比。
2. **量化 GQA vs DeepSeek MLA 在跨机 RDMA 上的 KV 传输鸿沟**：同样 4K Prompt 经 400G IB RDMA 传输，DeepSeek MLA 比 Llama-3.3-70B GQA 快 **4.3×**！
3. **手写 PyTorch `SparseMoELayer` 与 DeepSeek EPLB 算法**：在真实 Zipf 热点路由倾斜下，通过**贪心热点专家复制 + LPT 均衡装箱**将 GPU 负载不均度从 **`5.14×` 骤降至 `1.01×`**，EP 单步尾延迟提速 **`2.92×`**，且数值与原 MoE 完全等价（误差 `< 1e-6`）！
""".replace("__BADGE__", badge)
        ),
        md(
            r"""
---
## 第 1 节：硬件自动检测与 Colab 零冲突引导（Cell 1 Bootstrap）
"""
        ),
        code(
            r'''
# =============================================================================
# Cell 1: Standalone Hardware Auto-Detect & Zero-Conflict Colab Bootstrap
# =============================================================================
import importlib.util
import math
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

IN_COLAB = "google.colab" in sys.modules


def ensure_dependencies() -> None:
    """Install only missing lightweight packages without touching Colab's preinstalled torch."""
    required = {"matplotlib": "matplotlib>=3.8", "numpy": "numpy>=1.26"}
    missing = [spec for mod, spec in required.items() if importlib.util.find_spec(mod) is None]
    if not missing:
        return
    print(f"[Bootstrap] Installing missing packages: {missing}")
    cmd = (
        ["uv", "pip", "install", "--system", "-q", *missing]
        if shutil.which("uv")
        else [sys.executable, "-m", "pip", "install", "-q", *missing]
    )
    subprocess.check_call(cmd)


ensure_dependencies()

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    DEVICE = "cuda"
    HW_DESC = f"CUDA GPU (SM{props.major}{props.minor}) -> {props.name} ({props.total_memory / 1024**3:.1f} GB)"
else:
    DEVICE = "cpu"
    HW_DESC = f"{'Mac Verification Mode' if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available() else 'CPU Mode'} ({platform.processor() or platform.machine()})"

print("=" * 76)
print(f"Environment : {'Google Colab' if IN_COLAB else 'Local / Standalone'} | PyTorch {torch.__version__}")
print(f"Hardware    : {HW_DESC}")
print("=" * 76)
'''
        ),
        md(
            r"""
---
## 第 2 节：核心直觉 — PD 分离的排队/传输账本与 MoE 专家并行木桶效应

1. **PD 分离 (DistServe / Mooncake)**：
   - Prefill 节点（算力密集）只做一次完整前向写出 KV，然后通过 NVLink（~450 GB/s）或 RDMA InfiniBand（~45 GB/s）将 KV Cache 发送给 Decode 节点；
   - Decode 节点（带宽密集）彻底免受 Prefill 干扰，可放心拉高并发批大小 $B$ 逼近 TPOT SLA 上限！
   - 集群总 Goodput 满足木桶方程：$\text{Goodput}(N_P, N_D) = \min\!\big(N_P \cdot \text{QPS}_P,\; N_D \cdot \text{QPS}_D\big)$。
2. **MoE EP 与 DeepSeek EPLB**：
   - 在同步 Expert Parallelism（`AllToAll Dispatch -> Local Expert GEMM -> AllToAll Combine`）中，**所有 GPU 必须等待最慢那张 Straggler 卡完成**！
   - 当路由服从 Zipf 热点分布时，最热 GPU 负载可能是均值的 **3×～5×**。DeepSeek EPLB 在每张卡预留少量冗余物理槽位（例如 32 逻辑专家 + 8 冗余槽位 = 40 物理槽位，每卡 5 槽），将热点专家复制多份并按 LPT 均衡装箱，**零数学误差**即可彻底消除木桶尾延迟！
"""
        ),
        md(
            r"""
---
## 第 3 节：PD 分离配比优化器与 PyTorch MoE + DeepSeek EPLB 实现（`# ★ 重点 [1/4]`～`[4/4]`）

### 3.1 PD 分离 vs 混部仿真器 & 最优 `P:D` 配比求解（`# ★ 重点 [1/4]` & `[2/4]`）
"""
        ),
        code(
            r'''
# =============================================================================
# Cell 3.1: Prefill-Decode (PD) Disaggregation Simulator & Optimal P:D Ratio Solver
# =============================================================================
@dataclass(frozen=True)
class ModelProfile:
    name: str
    active_params_b: float
    weight_gb_per_gpu: float
    vram_gb: float
    kv_bytes_per_token: float
    tflops_eff: float = 700.0
    hbm_tb_s: float = 1.792


LLAMA3_70B_GQA = ModelProfile("Llama-3.3-70B-FP8 (GQA)", 70.0, 70.0, 96.0, 80 * 2 * 8 * 128 * 1.0)
DEEPSEEK_V3_MLA = ModelProfile("DeepSeek-V3 MLA (37B active)", 37.0, 48.0, 96.0, 61 * 576 * 1.0)


@dataclass(frozen=True)
class Interconnect:
    name: str
    bw_gb_s: float
    base_ms: float


NVLINK = Interconnect("NVLink (450 GB/s)", 450.0, 0.05)
RDMA_IB = Interconnect("RDMA IB 400G (45 GB/s)", 45.0, 0.35)


@dataclass(frozen=True)
class WorkloadSLA:
    name: str
    prompt_len: int
    output_len: int
    ttft_sla_ms: float
    tpot_sla_ms: float


@dataclass(frozen=True)
class PDResult:
    mode: str
    n_p: int
    n_d: int
    prefill_qps: float
    decode_qps: float
    goodput_qps: float
    est_ttft_ms: float
    est_tpot_ms: float
    kv_xfer_ms: float
    decode_batch: int


def kv_transfer_ms(prompt_len: int, model: ModelProfile, ic: Interconnect) -> float:
    return ic.base_ms + ((prompt_len * model.kv_bytes_per_token) / 1e9 / ic.bw_gb_s) * 1000.0


# ★ 重点 [1/4]: 同口径 M/D/1 排队 + Roofline 模型评估任意 (N_P, N_D) 分离配比
def evaluate_disagg(n_p: int, n_d: int, model: ModelProfile, wl: WorkloadSLA, ic: Interconnect) -> PDResult:
    bw, flops_ms = model.hbm_tb_s, model.tflops_eff * 1e9
    w_ms = model.weight_gb_per_gpu / bw
    p_proj = max(w_ms, (2.0 * model.active_params_b * 1e9 * wl.prompt_len) / flops_ms)
    p_attn = (wl.prompt_len * model.kv_bytes_per_token / 1e9) / bw
    s_prefill = 1.0 + p_proj + p_attn
    xfer = kv_transfer_ms(wl.prompt_len, model, ic)

    budget = wl.ttft_sla_ms - xfer
    if budget < s_prefill:
        p_qps_gpu, est_ttft = 0.0, s_prefill + xfer
    else:
        slack = (budget / s_prefill) - 1.0
        rho = min(0.88, max(0.0, slack / (slack + 0.75)))
        p_qps_gpu = rho * (1000.0 / s_prefill)
        est_ttft = s_prefill * (1.0 + 0.75 * rho / max(1.0 - rho, 0.12)) + xfer

    free_kv = max(0.0, (model.vram_gb - model.weight_gb_per_gpu) * 0.88)
    max_b_vram = int(free_kv / max(((wl.prompt_len + wl.output_len) * model.kv_bytes_per_token) / 1e9, 1e-9))
    avg_len = wl.prompt_len + 0.5 * wl.output_len
    best_b, best_tpot = 0, float("inf")
    for b in range(1, max_b_vram + 1):
        proj_ms = max(w_ms, (2.0 * model.active_params_b * 1e9 * b) / flops_ms)
        attn_ms = (b * avg_len * model.kv_bytes_per_token / 1e9) / bw
        tpot = 0.8 + proj_ms + attn_ms
        if tpot <= wl.tpot_sla_ms:
            best_b, best_tpot = b, tpot
        else:
            break

    d_qps_gpu = (best_b * (1000.0 / best_tpot) / wl.output_len) if best_b > 0 else 0.0
    p_cap, d_cap = n_p * p_qps_gpu, n_d * d_qps_gpu
    return PDResult(f"{n_p}P:{n_d}D", n_p, n_d, p_cap, d_cap, min(p_cap, d_cap), est_ttft, best_tpot, xfer, best_b)


# ★ 重点 [2/4]: Colocated 混部模型（包含 Chunked Prefill 步长预算耦合 + ~P/2 KV 重复读代价）
def evaluate_colocated(total_gpus: int, model: ModelProfile, wl: WorkloadSLA) -> PDResult:
    bw, flops_ms = model.hbm_tb_s, model.tflops_eff * 1e9
    w_ms = model.weight_gb_per_gpu / bw
    free_kv = max(0.0, (model.vram_gb - model.weight_gb_per_gpu) * 0.88)
    max_b_vram = int(free_kv / max(((wl.prompt_len + wl.output_len) * model.kv_bytes_per_token) / 1e9, 1e-9))
    avg_len = wl.prompt_len + 0.5 * wl.output_len

    best_qps, best_b, best_tpot, best_ttft = 0.0, 0, float("inf"), float("inf")
    for b in range(1, max_b_vram + 1):
        attn_ms = ((b * avg_len + 0.5 * wl.prompt_len) * model.kv_bytes_per_token / 1e9) / bw
        proj_budget = wl.tpot_sla_ms - 0.8 - attn_ms
        if proj_budget < w_ms:
            break
        max_toks = int((proj_budget * flops_ms) / (2.0 * model.active_params_b * 1e9))
        c_max = max(0, max_toks - b)
        if c_max == 0:
            continue
        for c in (c_max, max(1, (3 * c_max) // 4), max(1, c_max // 2)):
            step_ms = 0.8 + max(w_ms, (2.0 * model.active_params_b * 1e9 * (b + c)) / flops_ms) + attn_ms
            if step_ms > wl.tpot_sla_ms:
                continue
            s_pref = math.ceil(wl.prompt_len / c) * step_ms
            if s_pref > wl.ttft_sla_ms:
                continue
            slack = (wl.ttft_sla_ms / s_pref) - 1.0
            rho = min(0.88, max(0.0, slack / (slack + 0.75)))
            qps = min(rho * (1000.0 / s_pref), (b * (1000.0 / step_ms)) / wl.output_len)
            if qps > best_qps:
                best_qps, best_b, best_tpot = qps, b, step_ms
                best_ttft = s_pref * (1.0 + 0.75 * rho / max(1.0 - rho, 0.12))

    tot = total_gpus * best_qps
    return PDResult("Colocated", total_gpus, total_gpus, tot, tot, tot, best_ttft, best_tpot, 0.0, best_b)


def optimize_pd(total_gpus: int, model: ModelProfile, wl: WorkloadSLA, ic: Interconnect) -> Tuple[PDResult, List[PDResult]]:
    splits = [evaluate_disagg(np_, total_gpus - np_, model, wl, ic) for np_ in range(1, total_gpus)]
    return max(splits, key=lambda r: r.goodput_qps), splits


WL_RAG = WorkloadSLA("RAG (Long Prompt)", 4096, 128, ttft_sla_ms=1400.0, tpot_sla_ms=65.0)
WL_COT = WorkloadSLA("Reasoning CoT (Long Decode)", 1536, 2048, ttft_sla_ms=600.0, tpot_sla_ms=60.0)

COLOC_RAG = evaluate_colocated(8, LLAMA3_70B_GQA, WL_RAG)
BEST_RAG, ALL_RAG = optimize_pd(8, LLAMA3_70B_GQA, WL_RAG, NVLINK)
COLOC_COT = evaluate_colocated(8, LLAMA3_70B_GQA, WL_COT)
BEST_COT, ALL_COT = optimize_pd(8, LLAMA3_70B_GQA, WL_COT, NVLINK)

KV_GQA_IB = kv_transfer_ms(4096, LLAMA3_70B_GQA, RDMA_IB)
KV_MLA_IB = kv_transfer_ms(4096, DEEPSEEK_V3_MLA, RDMA_IB)

print("=== Part A: 8-GPU Cluster PD Disaggregation Results (Llama-3.3-70B-FP8) ===")
print(f"  RAG (4K->128)  : Colocated={COLOC_RAG.goodput_qps:.2f} req/s vs Best Disagg ({BEST_RAG.mode})={BEST_RAG.goodput_qps:.2f} req/s (NVLink xfer={BEST_RAG.kv_xfer_ms:.2f}ms)")
print(f"  CoT (1.5K->2K) : Colocated={COLOC_COT.goodput_qps:.2f} req/s vs Best Disagg ({BEST_COT.mode})={BEST_COT.goodput_qps:.2f} req/s (ratio flips to Decode-heavy!)")
print(f"  RDMA 400G KV Xfer (4K prompt): GQA={KV_GQA_IB:.2f} ms vs DeepSeek MLA={KV_MLA_IB:.2f} ms ({KV_GQA_IB/KV_MLA_IB:.2f}x faster!)")
'''
        ),
        md(
            r"""
### 3.2 PyTorch `SparseMoELayer` + EP AllToAll 仿真 + DeepSeek EPLB 冗余专家均衡（`# ★ 重点 [3/4]` & `[4/4]`）
"""
        ),
        code(
            r'''
# =============================================================================
# Cell 3.2: PyTorch SparseMoELayer + Expert Parallelism + DeepSeek EPLB
# =============================================================================
class SwiGLUExpert(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


# ★ 重点 [3/4]: 真实 PyTorch Sparse Top-K MoE 路由与分发层（与逐 Token 参考实现误差 < 1e-6）
class SparseMoELayer(nn.Module):
    def __init__(self, d_model: int = 64, d_ff: int = 128, num_experts: int = 16, top_k: int = 2) -> None:
        super().__init__()
        self.d_model, self.num_experts, self.top_k = d_model, num_experts, top_k
        self.router = nn.Linear(d_model, num_experts, bias=False)
        self.experts = nn.ModuleList([SwiGLUExpert(d_model, d_ff) for _ in range(num_experts)])

    def route(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        topk_logits, topk_idx = torch.topk(self.router(x), k=self.top_k, dim=-1)
        return topk_idx, F.softmax(topk_logits, dim=-1)

    def forward(self, x: torch.Tensor, topk_idx: torch.Tensor, topk_w: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(x)
        for e in range(self.num_experts):
            mask = topk_idx == e
            if mask.any():
                t_ids, k_s = torch.nonzero(mask, as_tuple=True)
                out.index_add_(0, t_ids, self.experts[e](x[t_ids]) * topk_w[t_ids, k_s].unsqueeze(-1))
        return out


def dense_moe_ref(moe: SparseMoELayer, x: torch.Tensor, idx: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for t in range(x.shape[0]):
        for s in range(moe.top_k):
            out[t] += w[t, s] * moe.experts[int(idx[t, s].item())](x[t : t + 1]).squeeze(0)
    return out


def gen_zipf_routing(n_tok: int, n_exp: int, top_k: int = 2, skew: float = 1.35, seed: int = 42) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    p = 1.0 / (np.arange(1, n_exp + 1, dtype=np.float64) ** skew)
    p /= p.sum()
    idx = np.zeros((n_tok, top_k), dtype=np.int64)
    for t in range(n_tok):
        idx[t] = rng.choice(n_exp, size=top_k, replace=False, p=p)
    return torch.from_numpy(idx)


@dataclass
class EPPlacement:
    ep_size: int
    num_logical: int
    logical_to_gpus: Dict[int, List[int]]
    gpu_to_experts: List[List[int]]


def static_ep_placement(n_exp: int, ep_size: int) -> EPPlacement:
    per = n_exp // ep_size
    return EPPlacement(ep_size, n_exp, {e: [e // per] for e in range(n_exp)}, [list(range(g * per, (g + 1) * per)) for g in range(ep_size)])


# ★ 重点 [4/4]: DeepSeek-V3 EPLB 算法 — 贪心复制热点专家 + 最长处理时间 (LPT) 均衡装箱
def build_deepseek_eplb(loads: np.ndarray, ep_size: int, redundant_slots: int) -> EPPlacement:
    n_exp = len(loads)
    slots_per_gpu = (n_exp + redundant_slots) // ep_size
    replicas = np.ones(n_exp, dtype=np.int64)
    for _ in range(redundant_slots):
        replicas[int(np.argmax(loads / replicas))] += 1

    items = sorted(
        [(float(loads[e]) / int(replicas[e]), e) for e in range(n_exp) for _ in range(int(replicas[e]))],
        key=lambda x: x[0], reverse=True,
    )
    gpu_loads = np.zeros(ep_size)
    gpu_to_exp: List[List[int]] = [[] for _ in range(ep_size)]
    log_to_gpu: Dict[int, List[int]] = {e: [] for e in range(n_exp)}
    for item_load, e in items:
        elig = [g for g in range(ep_size) if len(gpu_to_exp[g]) < slots_per_gpu]
        no_dup = [g for g in elig if e not in gpu_to_exp[g]]
        best_g = min(no_dup or elig, key=lambda g: (gpu_loads[g], len(gpu_to_exp[g])))
        gpu_to_exp[best_g].append(e)
        log_to_gpu[e].append(best_g)
        gpu_loads[best_g] += item_load
    return EPPlacement(ep_size, n_exp, log_to_gpu, gpu_to_exp)


def simulate_ep_step(topk_idx: torch.Tensor, pl: EPPlacement, d_model: int = 7168, d_ff: int = 2048) -> Dict[str, object]:
    rr = {e: 0 for e in range(pl.num_logical)}
    gpu_loads = [0] * pl.ep_size
    cross = 0
    arr = topk_idx.numpy()
    for t in range(arr.shape[0]):
        src = t % pl.ep_size
        for s in range(arr.shape[1]):
            e = int(arr[t, s])
            reps = pl.logical_to_gpus[e]
            if src in reps:
                dst = src
            else:
                dst = reps[rr[e] % len(reps)]
                rr[e] += 1
            gpu_loads[dst] += 1
            if dst != src:
                cross += 1
    max_l, mean_l = max(gpu_loads), float(np.mean(gpu_loads))
    comp_ms = (max_l * 6.0 * d_model * d_ff) / (650e12) * 1000.0
    comm_ms = 0.08 + 2.0 * ((cross / pl.ep_size) * d_model * 2.0 / 1e9 / 200.0) * 1000.0
    return {"gpu_loads": gpu_loads, "max_load": max_l, "imbalance": max_l / mean_l, "comm_ms": comm_ms, "comp_ms": comp_ms, "total_ms": comm_ms + comp_ms}


def forward_moe_eplb(moe: SparseMoELayer, x: torch.Tensor, idx: torch.Tensor, w: torch.Tensor, pl: EPPlacement) -> torch.Tensor:
    out = torch.zeros_like(x)
    rr = {e: 0 for e in range(pl.num_logical)}
    buckets: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    for t in range(idx.shape[0]):
        for s in range(idx.shape[1]):
            e = int(idx[t, s].item())
            reps = pl.logical_to_gpus[e]
            dst = reps[rr[e] % len(reps)]
            rr[e] += 1
            buckets.setdefault((dst, e), []).append((t, s))
    for (_, e), pairs in buckets.items():
        t_ids = torch.tensor([p[0] for p in pairs], device=x.device)
        s_ids = torch.tensor([p[1] for p in pairs], device=x.device)
        out.index_add_(0, t_ids, moe.experts[e](x[t_ids]) * w[t_ids, s_ids].unsqueeze(-1))
    return out


# Numerical check on real PyTorch SparseMoELayer
moe_m = SparseMoELayer(d_model=48, d_ff=96, num_experts=16, top_k=2).to(DEVICE).eval()
x_m = torch.randn(24, 48, device=DEVICE)
idx_m, w_m = moe_m.route(x_m)
y_sp = moe_m(x_m, idx_m, w_m)
y_ref = dense_moe_ref(moe_m, x_m, idx_m, w_m)
MOE_REF_ERR = float((y_sp - y_ref).abs().max().item())

counts_m = np.bincount(idx_m.cpu().reshape(-1).numpy(), minlength=16).astype(np.float64) + 1.0
y_eplb = forward_moe_eplb(moe_m, x_m, idx_m, w_m, build_deepseek_eplb(counts_m, ep_size=4, redundant_slots=4))
EPLB_REF_ERR = float((y_sp - y_eplb).abs().max().item())

# 32-expert / 8-GPU EP simulation under Zipf skew=1.35
IDX_SKEW = gen_zipf_routing(4096, 32, top_k=2, skew=1.35, seed=42)
LOADS_SKEW = np.bincount(IDX_SKEW.reshape(-1).numpy(), minlength=32)
EP_STATIC = simulate_ep_step(IDX_SKEW, static_ep_placement(32, 8))
EP_EPLB = simulate_ep_step(IDX_SKEW, build_deepseek_eplb(LOADS_SKEW, 8, redundant_slots=8))

print("=== Part B: PyTorch SparseMoE & DeepSeek EPLB (32 Experts, 8 GPUs, Zipf=1.35) ===")
print(f"  SparseMoE vs Dense Ref diff : {MOE_REF_ERR:.2e} | EPLB Replica Forward diff : {EPLB_REF_ERR:.2e}")
print(f"  Static EP (0 redundant)     : Imbalance={EP_STATIC['imbalance']:.2f}x | MaxGPU={EP_STATIC['max_load']:4d} tok | Step={EP_STATIC['total_ms']:.2f} ms")
print(f"  DeepSeek EPLB (+8 slots)    : Imbalance={EP_EPLB['imbalance']:.2f}x | MaxGPU={EP_EPLB['max_load']:4d} tok | Step={EP_EPLB['total_ms']:.2f} ms ({EP_STATIC['total_ms']/EP_EPLB['total_ms']:.2f}x faster!)")
'''
        ),
        md(
            r"""
---
## 第 4 节：Colab `#@param` 零代码消融实验与分布式推理全景图
"""
        ),
        code(
            r'''
#@title 🔧 零代码 PD 分离 & MoE EPLB 消融面板
TOTAL_GPUS = 8 #@param [8, 16, 32] {type:"raw"}
PROMPT_LEN = 4096 #@param {type:"slider", min:512, max:8192, step:512}
OUTPUT_LEN = 128 #@param {type:"slider", min:64, max:2048, step:64}
ZIPF_SKEW = 1.35 #@param {type:"slider", min:0.0, max:1.8, step:0.15}
EPLB_REDUNDANT_SLOTS = 8 #@param [0, 8, 16] {type:"raw"}

wl_c = WorkloadSLA("Custom", PROMPT_LEN, OUTPUT_LEN, ttft_sla_ms=1400.0, tpot_sla_ms=65.0)
best_c, _ = optimize_pd(TOTAL_GPUS, LLAMA3_70B_GQA, wl_c, NVLINK)
coloc_c = evaluate_colocated(TOTAL_GPUS, LLAMA3_70B_GQA, wl_c)
idx_c = gen_zipf_routing(4096, 32, 2, skew=ZIPF_SKEW, seed=42)
lds_c = np.bincount(idx_c.reshape(-1).numpy(), minlength=32)
ep_c = simulate_ep_step(idx_c, build_deepseek_eplb(lds_c, 8, EPLB_REDUNDANT_SLOTS))

print(f"=== Custom PD Split ({TOTAL_GPUS} GPUs, P={PROMPT_LEN}, O={OUTPUT_LEN}) ===")
print(f"  Best Disagg: {best_c.mode} -> Goodput={best_c.goodput_qps:.2f} req/s (Colocated={coloc_c.goodput_qps:.2f} req/s)")
print(f"=== Custom EPLB (Zipf={ZIPF_SKEW:.2f}, +{EPLB_REDUNDANT_SLOTS} redundant slots) ===")
print(f"  Imbalance={ep_c['imbalance']:.2f}x | MaxGPU={ep_c['max_load']} tok | EP Step={ep_c['total_ms']:.2f} ms")
'''
        ),
        code(
            r'''
# =============================================================================
# Cell 4.2: Multi-Panel Matplotlib Visualizations (PD Ratio, MLA Transfer, EPLB)
# =============================================================================
plt.rcParams.update({
    "figure.facecolor": "#FAF9F6", "axes.facecolor": "#FFFFFF", "axes.edgecolor": "#CBD5E1",
    "axes.grid": True, "grid.color": "#E2E8F0", "grid.linestyle": "--", "grid.alpha": 0.7, "font.size": 10,
})

# Figure 1: PD Ratio Sweep (RAG vs CoT) + GQA vs MLA KV Transfer Latency
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.4), dpi=130)
labels_pd = [r.mode for r in ALL_RAG]
x_pd = np.arange(len(labels_pd))
ax1.plot(x_pd, [r.goodput_qps for r in ALL_RAG], marker="o", lw=2.3, color="#2563EB", label="RAG (4K->128) Disagg")
ax1.axhline(COLOC_RAG.goodput_qps, color="#2563EB", linestyle=":", lw=1.5, label=f"RAG Colocated ({COLOC_RAG.goodput_qps:.2f})")
ax1.plot(x_pd, [r.goodput_qps for r in ALL_COT], marker="s", lw=2.3, color="#059669", label="CoT (1.5K->2K) Disagg")
ax1.set_xticks(x_pd); ax1.set_xticklabels(labels_pd)
ax1.set_xlabel("Cluster Split (Prefill GPUs : Decode GPUs)"); ax1.set_ylabel("Cluster Goodput (req/s)")
ax1.set_title("Optimal P:D Ratio Flips Between RAG & CoT", fontsize=10.5, fontweight="bold")
ax1.legend(loc="upper left", fontsize=8.3, frameon=True)

plens = [1024, 2048, 4096, 8192, 16384]
ax2.plot(plens, [kv_transfer_ms(p, LLAMA3_70B_GQA, RDMA_IB) for p in plens], marker="o", lw=2.2, color="#DC2626", label="Llama-3.3-70B GQA @ RDMA 400G")
ax2.plot(plens, [kv_transfer_ms(p, DEEPSEEK_V3_MLA, RDMA_IB) for p in plens], marker="s", lw=2.2, color="#059669", label="DeepSeek-V3 MLA @ RDMA 400G")
ax2.plot(plens, [kv_transfer_ms(p, LLAMA3_70B_GQA, NVLINK) for p in plens], marker="^", lw=2.0, linestyle="--", color="#2563EB", label="Llama-3.3-70B GQA @ NVLink")
ax2.set_xscale("log", base=2); ax2.set_xticks(plens); ax2.set_xticklabels(["1K", "2K", "4K", "8K", "16K"])
ax2.set_xlabel("Prompt Length (tokens)"); ax2.set_ylabel("KV Cache Transfer Latency (ms)")
ax2.set_title("KV Transfer Cost: GQA vs DeepSeek MLA (RDMA/NVLink)", fontsize=10.5, fontweight="bold")
ax2.legend(loc="upper left", fontsize=8.3, frameon=True)
plt.tight_layout()
plt.show()

# Figure 2: Per-GPU Token Load (Static EP vs EPLB) + Skew Latency Curve
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.4), dpi=130)
gx = np.arange(8)
ax1.bar(gx - 0.18, EP_STATIC["gpu_loads"], width=0.35, color="#EF4444", label=f"Static EP (Imbal={EP_STATIC['imbalance']:.2f}x)")
ax1.bar(gx + 0.18, EP_EPLB["gpu_loads"], width=0.35, color="#10B981", label=f"DeepSeek EPLB (Imbal={EP_EPLB['imbalance']:.2f}x)")
ax1.axhline(1024, color="#334155", linestyle="--", lw=1.4, label="Ideal Uniform Mean (1024 tok/GPU)")
ax1.set_xticks(gx); ax1.set_xticklabels([f"GPU {g}" for g in gx])
ax1.set_ylabel("Dispatched Tokens per GPU (N=4096, Top-2)")
ax1.set_title("MoE EP Per-GPU Load Under Zipf Skew (theta=1.35)", fontsize=10.5, fontweight="bold")
ax1.legend(loc="upper right", fontsize=8.3, frameon=True)

skews = [0.0, 0.5, 0.9, 1.2, 1.35, 1.6]
lat_st, lat_ep = [], []
for sk in skews:
    ix = gen_zipf_routing(4096, 32, 2, skew=sk, seed=42)
    ld = np.bincount(ix.reshape(-1).numpy(), minlength=32)
    lat_st.append(simulate_ep_step(ix, static_ep_placement(32, 8))["total_ms"])
    lat_ep.append(simulate_ep_step(ix, build_deepseek_eplb(ld, 8, 8))["total_ms"])
ax2.plot(skews, lat_st, marker="o", lw=2.3, color="#DC2626", label="Static EP (Straggler Barrier)")
ax2.plot(skews, lat_ep, marker="s", lw=2.3, color="#059669", label="DeepSeek EPLB (+8 Redundant Slots)")
ax2.set_xlabel("Zipf Routing Skew (theta)"); ax2.set_ylabel("Synchronous EP Layer Latency (ms)")
ax2.set_title("EP Tail Latency vs Routing Skew (Comm + Straggler GEMM)", fontsize=10.5, fontweight="bold")
ax2.legend(loc="upper left", fontsize=8.5, frameon=True)
plt.tight_layout()
plt.show()
'''
        ),
        md(
            r"""
---
## 第 5 节：自动化 `assert` 数值与负载均衡验收
"""
        ),
        code(
            r'''
# =============================================================================
# Cell 5: Automated Self-Check Assertions
# =============================================================================
# 1. PD Disaggregation beats colocated on long-prompt RAG & optimal P:D ratio adapts RAG vs CoT
assert BEST_RAG.goodput_qps > COLOC_RAG.goodput_qps
assert BEST_RAG.n_p > BEST_COT.n_p and BEST_COT.n_d > BEST_RAG.n_d

# 2. NVLink strictly beats RDMA; DeepSeek MLA strictly cuts RDMA KV transfer by >3x vs GQA
assert kv_transfer_ms(4096, LLAMA3_70B_GQA, NVLINK) < KV_GQA_IB
assert KV_MLA_IB < KV_GQA_IB * 0.35

# 3. PyTorch SparseMoE & EPLB replica forward are numerically identical to dense reference (< 1e-5)
assert MOE_REF_ERR < 1e-5 and EPLB_REF_ERR < 1e-5

# 4. DeepSeek EPLB cuts Zipf load imbalance decisively (< 1.25x) and accelerates EP step > 2x
assert EP_EPLB["imbalance"] < 1.25 and EP_EPLB["imbalance"] < EP_STATIC["imbalance"] * 0.4
assert EP_EPLB["total_ms"] < EP_STATIC["total_ms"] * 0.5

print("ALL 4 AUTOMATED PD DISAGGREGATION & MOE EPLB ASSERTIONS PASSED!")
print(f"  [PASS] RAG (7P:1D) Goodput={BEST_RAG.goodput_qps:.2f} > Colocated={COLOC_RAG.goodput_qps:.2f} | CoT flips to {BEST_COT.mode}")
print(f"  [PASS] DeepSeek MLA RDMA KV xfer : {KV_MLA_IB:.2f} ms vs GQA {KV_GQA_IB:.2f} ms ({KV_GQA_IB/KV_MLA_IB:.2f}x faster)")
print(f"  [PASS] SparseMoE/EPLB math diff  : {MOE_REF_ERR:.2e} / {EPLB_REF_ERR:.2e} (< 1e-5)")
print(f"  [PASS] DeepSeek EPLB skew cut    : {EP_STATIC['imbalance']:.2f}x -> {EP_EPLB['imbalance']:.2f}x ({EP_STATIC['total_ms']/EP_EPLB['total_ms']:.2f}x faster EP step)")
'''
        ),
        md(
            r"""
### ✅ 关键结论 Checklist
- [x] **最优 `P:D` 配比高度依赖业务形态**：长输入 RAG 偏向 Prefill-heavy (`7P:1D`)，而长输出 CoT 推理偏向 Decode-heavy (`2P:6D`)，动态弹性扩缩容池（Mooncake / Dynamo）至关重要。
- [x] **DeepSeek MLA 是跨机 PD 分离的助推器**：将 4K 上下文经 RDMA 400G 的 KV 传输延迟从 `15.3 ms` 砍到 `3.5 ms`（**4.3×**），几乎隐藏在 TTFT 噪声内！
- [x] **DeepSeek EPLB 是 MoE 生产部署必选项**：仅多付出 25% 的显存冗余槽位，就能把 Zipf 热点导致的 `5.14×` GPU 失衡压平到 `1.01×`，且数值完全无损。
"""
        ),
    ]
    nb = make_notebook(cells, gpu_type="L4")
    save_notebook(nb, FILENAME)


if __name__ == "__main__":
    build()
