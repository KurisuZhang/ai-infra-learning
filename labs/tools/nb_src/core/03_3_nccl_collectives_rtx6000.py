# ---
# jupyter:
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
# # Lab 3.3 — 集合通信与高速互联带宽实测：`AllReduce / AllGather / ReduceScatter / AllToAll`
#
# ![RTX PRO 6000 Exclusive](https://img.shields.io/badge/RTX_PRO_6000_96GB_Blackwell_%2F_Multi--GPU-专属实验-76B900?style=for-the-badge&logo=nvidia)
# [![GitHub Source](https://img.shields.io/badge/GitHub-查看源码-181717?style=for-the-badge&logo=github)](https://github.com/KurisuZhang/ai-infra-learning/blob/main/labs/notebooks/03_3_nccl_collectives_rtx6000.ipynb)
#
# > **为什么本实验属于 RTX PRO 6000 / 多卡服务器专属（Colab 单卡无法替代）？**
# > Google Colab（包括 Ultra L4/A100/H100）仅分配 **1 张单 GPU**，物理上不存在 NVLink、PCIe Gen5 P2P 或 InfiniBand RDMA 多卡拓扑，无法测量真实的 NCCL 跨卡 BusBW！
# >
# > **双轨可运行保障**：本 Notebook 在单卡/Mac CPU 上会**自动拉起真实双进程 `torch.distributed` (`gloo` 后端) 测量 4 大集合通信算子**，并用经典 Hockney $\alpha$-$\beta$ 通信模型将实测点与 **NVLink 4/5、PCIe Gen5 x16 (RTX PRO 6000)、InfiniBand NDR RDMA** 硬件天花板同图对比；放到多卡服务器后直接一键导出 `torchrun --backend nccl` 实测命令！

# %% [markdown]
# ## Stage 1 — 硬件/多卡拓扑探测与环境初始化

# %%
# ============================================================================
# Cell 1: Hardware & Multi-GPU Topology Auto-Detect
# ============================================================================
import importlib.util
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

IN_COLAB = ("google.colab" in sys.modules) or ("COLAB_RELEASE_TAG" in os.environ)
if IN_COLAB:
    missing = [p for p in ["matplotlib"] if importlib.util.find_spec(p) is None]
    if missing:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])

import matplotlib.pyplot as plt
import numpy as np
import torch

IS_CUDA = torch.cuda.is_available()
NUM_GPUS = torch.cuda.device_count() if IS_CUDA else 0
if IS_CUDA:
    props = torch.cuda.get_device_properties(0)
    HW_DESC = f"{NUM_GPUS}x {props.name} ({props.total_memory/1024**3:.1f} GB, SM{props.major}{props.minor})"
else:
    HW_DESC = f"Local CPU ({platform.machine()}) — Running Real 2-Rank Gloo Benchmark + Interconnect Roofline"

plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})
print(f"Environment : {'Google Colab (Single GPU)' if IN_COLAB else 'Standalone Server / Local'} | PyTorch {torch.__version__}")
print(f"Detected HW : {HW_DESC}")
if NUM_GPUS >= 2 and shutil.which("nvidia-smi"):
    try:
        print("\n--- nvidia-smi topo -m ---")
        print(subprocess.check_output(["nvidia-smi", "topo", "-m"], text=True)[:800])
    except Exception:
        pass
else:
    print("[Info] Multi-GPU NCCL requires >= 2 NVIDIA GPUs; running live 2-process Gloo collective benchmark locally!")

# %% [markdown]
# ## Stage 2 — 核心数学：`nccl-tests` 标准 `BusBW` 公式与 Hockney $\alpha$-$\beta$ 模型
#
# | 集合通信算子 | 典型 AI-Infra 场景 | `AlgBW` | **`BusBW` (NCCL Tests 标准换算)** |
# | :--- | :--- | :---: | :---: |
# | **`AllReduce`** | Megatron-TP、DDP | $S / t$ | **$2 \cdot \frac{N-1}{N} \cdot \text{AlgBW}$** |
# | **`AllGather`** | FSDP / ZeRO-3 权重重组、SP | $S / t$ | **$\frac{N-1}{N} \cdot \text{AlgBW}$** |
# | **`ReduceScatter`** | FSDP / ZeRO-2/3 梯度归约、SP | $S / t$ | **$\frac{N-1}{N} \cdot \text{AlgBW}$** |
# | **`AllToAll`** | DeepSeek-V3 MoE Expert Parallelism | $S / t$ | **$\frac{N-1}{N} \cdot \text{AlgBW}$** |
#
# **Hockney 延迟-带宽模型**：小消息受固定握手延迟 $\alpha$ 主导（Latency-Bound），大消息才逼近硬件链路峰值 $\beta$（Bandwidth-Bound）：
# $$T(M) = \alpha + \frac{M_{\text{bus}}}{\beta}, \qquad \text{BusBW}_{\text{eff}}(M) = \frac{M_{\text{bus}}}{\alpha + M_{\text{bus}} / \beta}$$

# %% [markdown]
# ## Stage 3 — 真实多进程 `torch.distributed` 基准实测（`Gloo` 本地直跑 / `NCCL` 多卡直跑）

# %%
# ============================================================================
# Cell 2: Standard BusBW Formula & Live Multi-Process Distributed Benchmark
# ============================================================================
# ★ 重点 [1/3]: NVIDIA nccl-tests 行业标准 BusBW 换算公式
def compute_busbw_gb_s(collective: str, total_bytes: int, latency_s: float, world_size: int) -> Tuple[float, float]:
    algbw = (total_bytes / latency_s) / 1e9
    if world_size <= 1:
        return algbw, 0.0
    factor = (world_size - 1) / world_size
    op = collective.lower()
    if op == "all_reduce":
        return algbw, algbw * 2.0 * factor
    if op in ("all_gather", "reduce_scatter", "all_to_all"):
        return algbw, algbw * factor
    raise ValueError(f"Unknown collective: {collective}")


def hockney_busbw_gb_s(msg_mb: float, alpha_us: float, peak_bw_gb_s: float, collective: str = "all_reduce", world_size: int = 8) -> float:
    """Hockney alpha-beta 模型预测不同消息尺寸下的有效 BusBW (GB/s)。"""
    factor = (2.0 if collective == "all_reduce" else 1.0) * (world_size - 1) / world_size
    bus_bytes = msg_mb * (1024.0**2) * factor
    t_s = (alpha_us * 1e-6) + (bus_bytes / (peak_bw_gb_s * 1e9))
    return (bus_bytes / t_s) / 1e9


# ★ 重点 [2/3]: 通过子进程拉起真实多进程 torch.distributed（避免 Jupyter mp.spawn 序列化冲突！）
# 当节点有 >=2 张 NVIDIA GPU 时自动使用 NCCL；否则在本地用 Gloo 绑定 127.0.0.1/lo0 实测真实进程间通信！
WORKER_CODE = r'''
import json, os, platform, sys, time
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

def worker(rank, world_size, backend, sizes_mb, iters, port, out_json):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    if backend == "gloo" and platform.system() == "Darwin":
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0")
    dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
    device = torch.device("cuda", rank) if backend == "nccl" else torch.device("cpu")
    if backend == "nccl":
        torch.cuda.set_device(rank)
    dtype = torch.bfloat16 if (backend == "nccl" and torch.cuda.is_bf16_supported()) else torch.float32
    elem_b = torch.tensor([], dtype=dtype).element_size()

    records = []
    for op in ("all_reduce", "all_gather", "reduce_scatter", "all_to_all"):
        for sz in sizes_mb:
            n_tot = max(world_size, int((sz * 1024 * 1024) // elem_b))
            n_tot = (n_tot // world_size) * world_size
            n_sh = n_tot // world_size
            actual_b = n_tot * elem_b

            if op == "all_reduce":
                buf = torch.ones(n_tot, dtype=dtype, device=device)
                fn = lambda: dist.all_reduce(buf, op=dist.ReduceOp.SUM)
            elif op == "all_gather":
                inp = torch.ones(n_sh, dtype=dtype, device=device)
                out = torch.empty(n_tot, dtype=dtype, device=device)
                fn = lambda: dist.all_gather_into_tensor(out, inp)
            elif op == "reduce_scatter":
                inp = torch.ones(n_tot, dtype=dtype, device=device)
                out = torch.empty(n_sh, dtype=dtype, device=device)
                if backend == "nccl":
                    fn = lambda: dist.reduce_scatter_tensor(out, inp, op=dist.ReduceOp.SUM)
                else:
                    fn = lambda: dist.reduce_scatter(out, list(inp.chunk(world_size)), op=dist.ReduceOp.SUM)
            else:
                inp = torch.ones(n_tot, dtype=dtype, device=device)
                out = torch.empty(n_tot, dtype=dtype, device=device)
                if backend == "nccl":
                    fn = lambda: dist.all_to_all_single(out, inp)
                else:
                    sc, rc = list(inp.chunk(world_size)), list(out.chunk(world_size))
                    def fn():
                        ops = []
                        for p in range(world_size):
                            if p == rank: rc[p].copy_(sc[p])
                            else:
                                ops.append(dist.P2POp(dist.isend, sc[p], p))
                                ops.append(dist.P2POp(dist.irecv, rc[p], p))
                        for req in dist.batch_isend_irecv(ops): req.wait()

            for _ in range(3): fn()
            if backend == "nccl": torch.cuda.synchronize(device)
            dist.barrier()
            t0 = time.perf_counter()
            for _ in range(iters): fn()
            if backend == "nccl": torch.cuda.synchronize(device)
            dist.barrier()
            avg_s = (time.perf_counter() - t0) / iters
            factor = (2.0 if op == "all_reduce" else 1.0) * (world_size - 1) / world_size
            algbw = (actual_b / avg_s) / 1e9
            records.append({"op": op, "size_mb": sz, "ms": avg_s * 1e3, "algbw": algbw, "busbw": algbw * factor})

    if rank == 0:
        with open(out_json, "w") as f:
            json.dump({"backend": backend, "world_size": world_size, "records": records}, f)
    dist.destroy_process_group()

if __name__ == "__main__":
    ws, bk, port, out_j = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4]
    sizes = [float(x) for x in sys.argv[5].split(",")]
    mp.spawn(worker, args=(ws, bk, sizes, 6, port, out_j), nprocs=ws, join=True)
'''


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def run_live_distributed_benchmark() -> Dict[str, object]:
    backend = "nccl" if NUM_GPUS >= 2 else "gloo"
    world_size = min(NUM_GPUS, 8) if NUM_GPUS >= 2 else 2
    sizes_str = "1,4,16,64" if backend == "nccl" else "0.25,1.0,4.0"
    with tempfile.TemporaryDirectory(prefix="dist_bench_") as td:
        script_p = Path(td) / "worker.py"
        out_p = Path(td) / "result.json"
        script_p.write_text(WORKER_CODE, encoding="utf-8")
        subprocess.check_call([sys.executable, str(script_p), str(world_size), backend, str(_free_port()), str(out_p), sizes_str])
        return json.loads(out_p.read_text(encoding="utf-8"))


live_dist = run_live_distributed_benchmark()
print(f"[Live Distributed Benchmark] backend={live_dist['backend'].upper()} | world_size={live_dist['world_size']}")
for r in live_dist["records"]:
    print(f"  {r['op']:14s} | {r['size_mb']:5.2f} MB | {r['ms']:6.3f} ms | AlgBW={r['algbw']:6.2f} GB/s | BusBW={r['busbw']:6.2f} GB/s")

# %% [markdown]
# ## Stage 4 — Colab/Server `#@param` 互联拓扑消融与 4 联集合通信看板

# %%
# ============================================================================
# Cell 3: #@param Interconnect Explorer & 4-Panel Collective Bandwidth Dashboard
# ============================================================================
#@title Interconnect & Collective Scaling Explorer (Modify & Re-run!)
WORLD_SIZE = 8 #@param [2, 4, 8] {type:"raw"}
COLLECTIVE_OP = "all_reduce" #@param ["all_reduce", "all_gather", "reduce_scatter", "all_to_all"]
MSG_SIZE_MB = 64 #@param [1, 4, 16, 64, 256] {type:"raw"}
MOE_EP_TOKENS_K = 16 #@param [4, 16, 32, 64] {type:"raw"}

# Interconnect profiles: (label, unidirectional_peak_GB_s, alpha_latency_us, color)
INTERCONNECTS = {
    "NVLink5_B200": ("NVLink 5 (B200, 900 GB/s uni)", 900.0, 5.0, "#2CA02C"),
    "NVLink4_H100": ("NVLink 4 (H100, 450 GB/s uni)", 450.0, 7.0, "#1F77B4"),
    "PCIe5_RTX6000": ("PCIe Gen5 x16 (RTX PRO 6000, 64 GB/s)", 64.0, 14.0, "#F0AD4E"),
    "IB_NDR_400G": ("InfiniBand NDR 400G (50 GB/s uni)", 50.0, 18.0, "#D9534F"),
}

# ★ 重点 [3/3]: 为什么 RTX PRO 6000 多卡服务器适合 DP/FSDP/PP/EP 而不宜盲目跨 PCIe 做大 TP？
# PCIe Gen5 x16 单向带宽 ~64 GB/s (H100 NVLink 为 450 GB/s -> 差 7x)，
# 但借助 96GB 超大单卡显存，单卡即可免 TP 跑 32B/70B，把多卡留给低通信频次的 DP / FSDP2 / PP！
sizes_mb = np.array([0.0625, 0.25, 1.0, 4.0, 16.0, 64.0, 256.0])

fig, axes = plt.subplots(2, 2, figsize=(14, 8.8))
fig.suptitle(
    f"NCCL Collectives & Interconnect Scaling | N={WORLD_SIZE}, Op={COLLECTIVE_OP}, Live={live_dist['backend'].upper()} ({live_dist['world_size']} ranks)",
    fontsize=12.5,
    fontweight="bold",
    y=0.98,
)

# Panel (a): Hockney BusBW Ramp vs Message Size (Latency-Bound -> Bandwidth-Bound)
ax = axes[0, 0]
for _, (lbl, bw, alpha, col) in INTERCONNECTS.items():
    curve = [hockney_busbw_gb_s(float(s), alpha, bw, COLLECTIVE_OP, WORLD_SIZE) for s in sizes_mb]
    ax.semilogx(sizes_mb, curve, "o-", color=col, lw=2.2, label=lbl)
ax.axvline(MSG_SIZE_MB, color="#666666", ls=":", lw=1.2)
ax.set_title(f"(a) {COLLECTIVE_OP} BusBW Saturation Curve (N={WORLD_SIZE})")
ax.set_xlabel("Message Size (MB, log scale)")
ax.set_ylabel("Effective BusBW (GB/s)")
ax.legend(fontsize=7.5, loc="upper left")

# Panel (b): Live Measured Multi-Process Collectives (Real Gloo or Live NCCL!)
ax = axes[0, 1]
ops_order = ["all_reduce", "all_gather", "reduce_scatter", "all_to_all"]
max_sz = max(r["size_mb"] for r in live_dist["records"])
live_alg = [next(r["algbw"] for r in live_dist["records"] if r["op"] == o and r["size_mb"] == max_sz) for o in ops_order]
live_bus = [next(r["busbw"] for r in live_dist["records"] if r["op"] == o and r["size_mb"] == max_sz) for o in ops_order]
xp = np.arange(len(ops_order))
ax.bar(xp - 0.18, live_alg, width=0.35, color="#1F77B4", label="Measured AlgBW")
ax.bar(xp + 0.18, live_bus, width=0.35, color="#2CA02C", label="Measured BusBW")
ax.set_xticks(xp)
ax.set_xticklabels(["AllReduce", "AllGather", "Reduce\nScatter", "AllToAll"])
ax.set_title(f"(b) Live {live_dist['backend'].upper()} Measured ({live_dist['world_size']} Ranks @ {max_sz} MB)")
ax.set_ylabel("Bandwidth (GB/s)")
ax.legend(fontsize=8.5)

# Panel (c): Communication Time per Collective @ MSG_SIZE_MB across Interconnects
ax = axes[1, 0]
short_lbls = ["NVLink 5\n(B200)", "NVLink 4\n(H100)", "PCIe Gen5\n(RTX PRO 6000)", "IB NDR\n(400G)"]
lat_ms_list = []
for _, (_, bw, alpha, _) in INTERCONNECTS.items():
    bus_bw = hockney_busbw_gb_s(float(MSG_SIZE_MB), alpha, bw, COLLECTIVE_OP, WORLD_SIZE)
    factor = (2.0 if COLLECTIVE_OP == "all_reduce" else 1.0) * (WORLD_SIZE - 1) / WORLD_SIZE
    bus_bytes = MSG_SIZE_MB * (1024.0**2) * factor
    lat_ms_list.append((bus_bytes / (bus_bw * 1e9)) * 1e3)
bars = ax.bar(short_lbls, lat_ms_list, color=["#2CA02C", "#1F77B4", "#F0AD4E", "#D9534F"], width=0.55)
for b, val in zip(bars, lat_ms_list):
    ax.text(b.get_x() + b.get_width() / 2, val + max(lat_ms_list) * 0.03, f"{val:.2f} ms", ha="center", va="bottom", fontweight="bold", fontsize=8.5)
ax.set_ylim(0, max(lat_ms_list) * 1.22)
ax.set_title(f"(c) {COLLECTIVE_OP} Latency @ {MSG_SIZE_MB} MB (N={WORLD_SIZE})")
ax.set_ylabel("Collective Latency (ms, lower is better)")

# Panel (d): DeepSeek-V3 MoE Expert Parallelism AllToAll Dispatch+Combine Latency
ax = axes[1, 1]
# DeepSeek-V3 top-8 routing, hidden=7168, FP8 dispatch (1B) + BF16 combine (2B)
tokens = MOE_EP_TOKENS_K * 1024
a2a_mb = (tokens * 8 * 7168 * (1 + 2)) / (1024.0**2)
ep_ms = []
for _, (_, bw, alpha, _) in INTERCONNECTS.items():
    bus_bw = hockney_busbw_gb_s(a2a_mb, alpha, bw, "all_to_all", WORLD_SIZE)
    bus_bytes = a2a_mb * (1024.0**2) * (WORLD_SIZE - 1) / WORLD_SIZE
    ep_ms.append((bus_bytes / (bus_bw * 1e9)) * 1e3)
b2 = ax.bar(short_lbls, ep_ms, color=["#2CA02C", "#1F77B4", "#F0AD4E", "#D9534F"], width=0.55)
for b, val in zip(b2, ep_ms):
    ax.text(b.get_x() + b.get_width() / 2, val + max(ep_ms) * 0.03, f"{val:.2f} ms", ha="center", va="bottom", fontweight="bold", fontsize=8.5)
ax.set_ylim(0, max(ep_ms) * 1.22)
ax.set_title(f"(d) MoE AllToAll (Dispatch FP8 + Combine BF16, {MOE_EP_TOKENS_K}K tok)")
ax.set_ylabel("Per-Layer AllToAll Time (ms)")

plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.show()

# %% [markdown]
# ## Stage 5 — 自动化 `assert` 自检与多卡 RTX PRO 6000 `torchrun` 一键命令

# %%
# ============================================================================
# Cell 4: Automated Self-Check Assertions & Multi-GPU Launch Command
# ============================================================================
# 1. NCCL BusBW exact mathematical ratios (N=8)
alg_ar, bus_ar = compute_busbw_gb_s("all_reduce", 1_000_000_000, 0.01, world_size=8)
alg_ag, bus_ag = compute_busbw_gb_s("all_gather", 1_000_000_000, 0.01, world_size=8)
assert abs(alg_ar - 100.0) < 1e-5
assert abs(bus_ar - 100.0 * 2.0 * 7 / 8) < 1e-5
assert abs(bus_ag - 100.0 * 7 / 8) < 1e-5

# 2. Hockney physical upper-bound sanity: BusBW monotonically grows with message size & never exceeds link peak!
for _, (lbl, bw, alpha, _) in INTERCONNECTS.items():
    small_bw = hockney_busbw_gb_s(0.0625, alpha, bw, "all_reduce", 8)
    large_bw = hockney_busbw_gb_s(256.0, alpha, bw, "all_reduce", 8)
    assert 0.0 < small_bw < large_bw <= bw, f"Hockney sanity failed for {lbl}"

# 3. Live distributed run executed all 4 collective types cleanly with positive bandwidth!
live_ops_seen = {r["op"] for r in live_dist["records"]}
assert live_ops_seen == {"all_reduce", "all_gather", "reduce_scatter", "all_to_all"}
assert all(r["busbw"] > 0.0 for r in live_dist["records"])

print("=" * 76)
print("ALL NCCL / COLLECTIVE BANDWIDTH SELF-CHECKS PASSED!")
print(f"  [OK] Live {live_dist['backend'].upper()} ({live_dist['world_size']} ranks) ran all 4 collectives @ max {max_sz} MB:")
for o, b in zip(ops_order, live_bus):
    print(f"       - {o:14s}: BusBW = {b:.2f} GB/s")
print("  [Run on Multi-GPU Server]:")
print("    torchrun --nproc_per_node=4 labs/03_distributed/lab3_3_nccl_collectives_gpu.py --backend nccl --sizes-mb 4 16 64 256")
print("=" * 76)

# %% [markdown]
# ### 关键结论 Checklist
# - [x] **用 `BusBW` 而不是 `AlgBW` 验收集群健康度**：`AllReduce` 含 $2\frac{N-1}{N}$ 系数，`AllGather/ReduceScatter/AllToAll` 含 $\frac{N-1}{N}$ 系数，大包 `BusBW` 应逼近链路理论峰值的 75%–85%。
# - [x] **合并小张量消除 $\alpha$ 延迟墙**：小消息（< 1 MB）严重受限于握手延迟，这就是 DDP Gradient Bucketing 和 FSDP2 参数合并的核心动机。
# - [x] **RTX PRO 6000 多卡配置建议**：优先充分发挥单卡 96GB 免 TP 优势，把 PCIe Gen5 互联留给可通信重叠的 FSDP2 / DP / PP。
