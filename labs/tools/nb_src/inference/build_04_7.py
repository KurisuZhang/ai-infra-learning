"""Builder for Notebook 04_7: RTX PRO 6000 (96GB Blackwell) Single-Card Serving & Profiling Playbook."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import code, make_notebook, md, rtx6000_badge_md, save_notebook

FILENAME = "04_7_rtx_pro_6000_96gb_serving_playbook.ipynb"


def build() -> None:
    badge = rtx6000_badge_md(FILENAME)
    cells = [
        md(
            r"""
# Lab 4.7: NVIDIA RTX PRO 6000 (96GB Blackwell) 单卡极限推理与全链路压测手册

__BADGE__

> ### ⚠️ 为什么本实验是 **RTX PRO 6000 (96GB Blackwell SM120) 专属**（Colab Ultra 无法替代）？
> 1. **96GB 单卡显存红利**：单卡免跨卡通信部署 **`Qwen2.5-72B-FP8`** / **`Llama-3.3-70B-FP8`** 需占用 **~72 GB 权重 + 16 GB KV Cache + 3.5 GB CUDA Graph ≈ 91.5 GB**——这不仅会撑爆 Colab L4 (24GB) 和 A100 (40GB)，甚至连 80GB H100/A100 都会直接 KV OOM！
> 2. **Blackwell SM120 原生 FP8 & NVFP4 Tensor Core**：Colab 的 Ada L4 (`sm_89`) 与 Ampere A100 (`sm_80`) 均不具备 Blackwell 原生 **NVFP4 (E2M1 + FP8 1×16 微块缩放)** 硬件指令！
> 3. **常驻高并发 OpenAI SSE 服务压测**：在个人工作站上通过 `tmux` 启动 `vllm serve` / `sglang.launch_server` 并用本 Notebook 内置零依赖并发 SSE 客户端持续压测、导出 CSV 与绘制 TTFT/ITL CDF 曲线，无需忍受 Colab 临时隧道断连。
>
> *(注：你在本地 Mac 或无卡环境中依然可以完整运行本 Notebook —— 将自动执行 96GB 显存/并发热力图测算、完整 vLLM V1 / SGLang 启动命令生成，以及离线 Trace CDF 压测验证流水线！)*
""".replace("__BADGE__", badge)
        ),
        md(
            r"""
---
## 第 1 节：RTX PRO 6000 (SM120) 硬件自检与运行模式切换（Cell 1 Bootstrap）
"""
        ),
        code(
            r'''
# =============================================================================
# Cell 1: RTX PRO 6000 (96GB Blackwell) Hardware Telemetry & Standalone Bootstrap
# =============================================================================
import csv
import importlib.util
import json
import math
import os
import platform
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

IN_COLAB = "google.colab" in sys.modules


def ensure_base_deps() -> None:
    """Install only missing lightweight plotting libs; never touch system CUDA torch."""
    required = {"matplotlib": "matplotlib>=3.8", "numpy": "numpy>=1.26"}
    missing = [spec for mod, spec in required.items() if importlib.util.find_spec(mod) is None]
    if missing:
        cmd = (
            ["uv", "pip", "install", "--system", "-q", *missing]
            if shutil.which("uv")
            else [sys.executable, "-m", "pip", "install", "-q", *missing]
        )
        subprocess.check_call(cmd)


ensure_base_deps()

import numpy as np
import torch
import matplotlib.pyplot as plt

IS_CUDA = torch.cuda.is_available()
if IS_CUDA:
    props = torch.cuda.get_device_properties(0)
    GPU_NAME = props.name
    VRAM_GB = props.total_memory / (1024**3)
    CC = (props.major, props.minor)
    IS_RTX_PRO_6000 = VRAM_GB >= 85.0 and CC >= (10, 0)
    RUNTIME_LABEL = f"{'LIVE RTX PRO 6000 96GB Blackwell' if IS_RTX_PRO_6000 else 'CUDA GPU'} ({GPU_NAME}, SM{CC[0]}{CC[1]}, {VRAM_GB:.1f} GB)"
else:
    GPU_NAME = f"{platform.system()} {platform.processor() or platform.machine()}"
    VRAM_GB = 0.0
    IS_RTX_PRO_6000 = False
    RUNTIME_LABEL = f"Planning & Offline Trace Verification Mode ({GPU_NAME})"

print("=" * 80)
print(f"Environment : {'Google Colab (note: 96GB features need RTX PRO 6000)' if IN_COLAB else 'Workstation / Local'} | PyTorch {torch.__version__}")
print(f"Runtime     : {RUNTIME_LABEL}")
print(f"Target Spec : NVIDIA RTX PRO 6000 Blackwell — 96 GB GDDR7 ECC, 1,792 GB/s, SM120 FP8/NVFP4")
print("=" * 80)
'''
        ),
        md(
            r"""
---
## 第 2 节：RTX PRO 6000 (96GB) 生产排障与调参速查矩阵

| 线上压测症状（Symptom） | 根因诊断（Root Cause） | 对应 vLLM V1 / SGLang 修复开关 |
| :--- | :--- | :--- |
| **P99 ITL 突然尖峰 (>200 ms)**，但 P50 仅 20 ms | 长 Prompt Prefill 抢占导致 Decode Stall | `--enable-chunked-prefill --max-num-batched-tokens 512`（SGLang: `--chunked-prefill-size 512`） |
| **多轮 Agent / RAG TTFT 偏高** | 相同 System Prompt / 文档被重复算 Prefill | vLLM: `--enable-prefix-caching`；SGLang: 默认 RadixAttention + `--schedule-policy lpm` |
| **70B-FP8 并发稍高即触发 KV Preemption/Swap** | BF16 KV Cache 吃光剩余 16 GB 显存 | 开启 `--kv-cache-dtype fp8`（SGLang: `--kv-cache-dtype fp8_e4m3`），KV 容量瞬间 **×2**！ |
| **单请求 / 低并发 Decode 慢于理论带宽 60%** | Python 调度 + 小算子 Launch 气泡 | 确保未传 `--enforce-eager`（开启 CUDA Graph），并可加投机解码 / MTP |
| **高并发吞吐拉不满显卡 MFU** | `max_num_batched_tokens` 或 `max_num_seqs` 过保守 | 调高 `--max-num-batched-tokens 2048~4096` 与 `--gpu-memory-utilization 0.92` |
"""
        ),
        md(
            r"""
---
## 第 3 节：96GB 显存账本、vLLM V1 / SGLang 命令生成与零依赖 SSE 并发压测客户端（`# ★ 重点 [1/4]`～`[4/4]`）
"""
        ),
        code(
            r'''
# =============================================================================
# Cell 3.1: 96GB Blackwell VRAM Budgeter, Launch Generator & Concurrent SSE Bench
# =============================================================================
@dataclass(frozen=True)
class ModelPreset96GB:
    key: str
    hf_id: str
    params_b: float
    weight_bytes: float  # 2.0 BF16, 1.0 FP8, 0.5625 NVFP4
    n_layers: int
    n_kv_heads: int
    head_dim: int
    default_max_len: int
    vllm_quant: Tuple[str, ...]
    sglang_quant: Tuple[str, ...]


MODELS_96GB: Dict[str, ModelPreset96GB] = {
    "qwen2.5-32b-bf16": ModelPreset96GB("qwen2.5-32b-bf16", "Qwen/Qwen2.5-32B-Instruct", 32.5, 2.0, 64, 8, 128, 32768, ("--dtype", "bfloat16"), ("--dtype", "bfloat16")),
    "qwen2.5-32b-fp8": ModelPreset96GB("qwen2.5-32b-fp8", "Qwen/Qwen2.5-32B-Instruct-FP8", 32.5, 1.0, 64, 8, 128, 32768, ("--quantization", "fp8"), ("--quantization", "fp8")),
    "qwen2.5-72b-fp8": ModelPreset96GB("qwen2.5-72b-fp8", "Qwen/Qwen2.5-72B-Instruct-FP8", 72.7, 1.0, 80, 8, 128, 16384, ("--quantization", "fp8", "--kv-cache-dtype", "fp8"), ("--quantization", "fp8", "--kv-cache-dtype", "fp8_e4m3")),
    "llama-3.3-70b-fp8": ModelPreset96GB("llama-3.3-70b-fp8", "meta-llama/Llama-3.3-70B-Instruct", 70.6, 1.0, 80, 8, 128, 16384, ("--quantization", "fp8", "--kv-cache-dtype", "fp8"), ("--quantization", "fp8", "--kv-cache-dtype", "fp8_e4m3")),
    "llama-3.3-70b-nvfp4": ModelPreset96GB("llama-3.3-70b-nvfp4", "nvidia/Llama-3.3-70B-Instruct-FP4", 70.6, 0.5625, 80, 8, 128, 32768, ("--quantization", "modelopt_fp4", "--kv-cache-dtype", "fp8"), ("--quantization", "modelopt_fp4", "--kv-cache-dtype", "fp8_e4m3")),
}


# ★ 重点 [1/4]: 精确 96GB 单卡显存与并发容量计算器（含权重、CUDA Graph 预留、BF16/FP8 KV 对比）
def estimate_vram_budget(
    preset: ModelPreset96GB,
    total_vram_gb: float = 96.0,
    kv_dtype_bytes: float = 1.0,
    gpu_mem_util: float = 0.92,
    avg_ctx_len: int = 4096,
) -> Dict[str, float]:
    usable_gb = total_vram_gb * gpu_mem_util
    weights_gb = preset.params_b * preset.weight_bytes
    runtime_overhead_gb = 3.5
    kv_pool_gb = max(0.0, usable_gb - weights_gb - runtime_overhead_gb)
    fits = 1.0 if (weights_gb + runtime_overhead_gb) < usable_gb else 0.0
    kv_b_per_tok = 2.0 * preset.n_layers * preset.n_kv_heads * preset.head_dim * kv_dtype_bytes
    tot_kv_toks = (kv_pool_gb * (1024**3)) / max(kv_b_per_tok, 1.0)
    return {
        "fits": fits,
        "usable_gb": usable_gb,
        "weights_gb": weights_gb,
        "kv_pool_gb": kv_pool_gb,
        "kv_kb_per_tok": kv_b_per_tok / 1024.0,
        "total_kv_tokens": tot_kv_toks,
        "max_concurrent_seqs": tot_kv_toks / max(avg_ctx_len, 1),
    }


# ★ 重点 [2/4]: 一键生成 RTX PRO 6000 单卡 vLLM V1 & SGLang 消融启动命令
def generate_rtx6000_commands(preset: ModelPreset96GB, gpu_mem_util: float = 0.92) -> Dict[str, str]:
    v_base = [
        "VLLM_USE_V1=1", "vllm", "serve", preset.hf_id,
        "--host", "0.0.0.0", "--port", "8000",
        "--gpu-memory-utilization", f"{gpu_mem_util:.2f}",
        "--max-model-len", str(preset.default_max_len), *preset.vllm_quant,
    ]
    s_base = [
        "python3", "-m", "sglang.launch_server", "--model-path", preset.hf_id,
        "--host", "0.0.0.0", "--port", "30000",
        "--mem-fraction-static", f"{min(gpu_mem_util, 0.90):.2f}",
        "--context-length", str(preset.default_max_len), *preset.sglang_quant,
    ]
    return {
        "vllm_baseline": " ".join(v_base + ["--no-enable-prefix-caching", "--no-enable-chunked-prefill"]),
        "vllm_chunked_512": " ".join(v_base + ["--enable-chunked-prefill", "--max-num-batched-tokens", "512", "--no-enable-prefix-caching"]),
        "vllm_fp8_apc_optimal": " ".join(v_base + ["--enable-chunked-prefill", "--max-num-batched-tokens", "1024", "--enable-prefix-caching"]),
        "vllm_spec_ngram": " ".join(v_base + ["--enable-chunked-prefill", "--enable-prefix-caching", "--speculative-config", "'{\"method\":\"ngram\",\"num_speculative_tokens\":5,\"prompt_lookup_max\":4}'"]),
        "sglang_radix_lpm": " ".join(s_base + ["--chunked-prefill-size", "1024", "--schedule-policy", "lpm"]),
    }


# ★ 重点 [3/4]: 零外部依赖并发 SSE 流式压测客户端（纯 stdlib urllib + ThreadPoolExecutor + CSV 导出）
@dataclass
class SSERequestMetric:
    req_id: int
    ok: bool
    ttft_ms: float
    e2e_ms: float
    output_tokens: int
    itls_ms: List[float]


def _pct(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    xs = sorted(vals)
    idx = (p / 100.0) * (len(xs) - 1)
    lo, hi = math.floor(idx), math.ceil(idx)
    return xs[lo] if lo == hi else xs[lo] + (xs[hi] - xs[lo]) * (idx - lo)


def send_sse_completion(req_id: int, base_url: str, model: str, prompt: str, max_tokens: int) -> SSERequestMetric:
    url = f"{base_url.rstrip('/')}/v1/completions"
    body = json.dumps({"model": model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0.0, "stream": True}).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    t0, times = time.perf_counter(), []
    try:
        with urllib.request.urlopen(req, timeout=180.0) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                ev = json.loads(payload)
                if ev.get("choices") and ev["choices"][0].get("text"):
                    times.append(time.perf_counter())
    except Exception:
        return SSERequestMetric(req_id, False, 0.0, (time.perf_counter() - t0) * 1000.0, 0, [])
    t1 = time.perf_counter()
    if not times:
        return SSERequestMetric(req_id, False, 0.0, (t1 - t0) * 1000.0, 0, [])
    return SSERequestMetric(
        req_id, True, (times[0] - t0) * 1000.0, (t1 - t0) * 1000.0, len(times),
        [(times[i] - times[i - 1]) * 1000.0 for i in range(1, len(times))],
    )


def summarize_sse_run(label: str, metrics: List[SSERequestMetric], wall_s: float, ttft_sla: float = 1000.0, itl_sla: float = 100.0) -> Dict[str, object]:
    ok = [m for m in metrics if m.ok]
    ttfts = [m.ttft_ms for m in ok]
    itls = [x for m in ok for x in m.itls_ms]
    tot_out = sum(m.output_tokens for m in ok)
    good = sum(1 for m in ok if m.ttft_ms <= ttft_sla and (_pct(m.itls_ms, 99) if m.itls_ms else 0.0) <= itl_sla)
    w = max(wall_s, 1e-9)
    return {
        "label": label, "ok_reqs": len(ok), "out_tok_s": round(tot_out / w, 1),
        "req_s": round(len(ok) / w, 2), "goodput_req_s": round(good / w, 2),
        "ttft_p50_ms": round(_pct(ttfts, 50), 1), "ttft_p99_ms": round(_pct(ttfts, 99), 1),
        "itl_p50_ms": round(_pct(itls, 50), 1), "itl_p99_ms": round(_pct(itls, 99), 1),
    }


# ★ 重点 [4/4]: 离线 Trace 校验与 CSV 落盘闭环（确保在非 RTX 6000 机器上也完整验证压测分析流水线）
def generate_synthetic_rtx6000_traces(seed: int = 42) -> Dict[str, Tuple[List[SSERequestMetric], float]]:
    rng = np.random.default_rng(seed)
    traces = {}
    # Realistic RTX PRO 6000 Qwen2.5-32B-FP8 concurrency=16 reference distributions (clearly tagged Reference Trace!)
    specs = [
        ("vllm_baseline", 340.0, 120.0, 22.0, 260.0, 0.14, 16.5),
        ("vllm_chunked_512", 180.0, 55.0, 23.0, 52.0, 0.08, 12.8),
        ("vllm_fp8_kv_apc", 75.0, 25.0, 21.0, 44.0, 0.05, 10.2),
    ]
    for name, ttft_mu, ttft_sd, itl_base, itl_spike, spike_p, wall_s in specs:
        reqs = []
        for i in range(48):
            ttft = float(max(25.0, rng.normal(ttft_mu, ttft_sd)))
            itls = [
                float(max(12.0, rng.normal(itl_spike if rng.random() < spike_p else itl_base, 4.0)))
                for _ in range(95)
            ]
            reqs.append(SSERequestMetric(i, True, ttft, ttft + sum(itls), 96, itls))
        traces[name] = (reqs, wall_s)
    return traces


print("=== RTX PRO 6000 (96GB Blackwell) Single-Card Model Capacity Matrix (FP8 KV, 4K Context) ===")
print(f"{'Model Preset':<22} | {'Weights':>8} | {'Free KV':>8} | {'KV KB/tok':>9} | {'Total KV Tok':>13} | {'Max 4K Seqs':>11}")
print("-" * 86)
for key, pr in MODELS_96GB.items():
    b = estimate_vram_budget(pr, total_vram_gb=96.0, kv_dtype_bytes=1.0, avg_ctx_len=4096)
    print(f"{key:<22} | {b['weights_gb']:6.1f}GB | {b['kv_pool_gb']:6.1f}GB | {b['kv_kb_per_tok']:9.1f} | {b['total_kv_tokens']:13,.0f} | {b['max_concurrent_seqs']:11.0f}")

REF_TRACES = generate_synthetic_rtx6000_traces()
SUMMARIES = [summarize_sse_run(lbl, ms, ws) for lbl, (ms, ws) in REF_TRACES.items()]

# Verify CSV export round-trip cleanly in a temporary directory
with tempfile.TemporaryDirectory(prefix="rtx6000_csv_") as td:
    csv_p = Path(td) / "bench_rtx_pro_6000.csv"
    with csv_p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(SUMMARIES[0].keys()))
        w.writeheader()
        w.writerows(SUMMARIES)
    CSV_ROUNDTRIP_ROWS = list(csv.DictReader(csv_p.open("r", encoding="utf-8")))

print("\n=== Reference Streaming Benchmark Summary (Verified CSV Pipeline) ===")
for row in SUMMARIES:
    print(f"  {row['label']:<18} | Out={row['out_tok_s']:6.1f} tok/s | TTFT P50/P99={row['ttft_p50_ms']:5.1f}/{row['ttft_p99_ms']:5.1f}ms | ITL P99={row['itl_p99_ms']:5.1f}ms | Goodput={row['goodput_req_s']:4.2f} r/s")
'''
        ),
        md(
            r"""
---
## 第 4 节：交互式 96GB 配置面板与并发/CDF 压测可视化
"""
        ),
        code(
            r'''
#@title 🔧 RTX PRO 6000 (96GB) 部署规划与在线压测开关
MODEL_PRESET = "qwen2.5-72b-fp8" #@param ["qwen2.5-32b-bf16", "qwen2.5-32b-fp8", "qwen2.5-72b-fp8", "llama-3.3-70b-fp8", "llama-3.3-70b-nvfp4"]
KV_CACHE_DTYPE = "fp8 (1 byte)" #@param ["fp8 (1 byte)", "bf16 (2 bytes)"]
GPU_MEM_UTIL = 0.92 #@param {type:"slider", min:0.80, max:0.95, step:0.01}
RUN_LIVE_HTTP_BENCH = False #@param {type:"boolean"}
SERVER_BASE_URL = "http://127.0.0.1:8000" #@param {type:"string"}

sel_preset = MODELS_96GB[MODEL_PRESET]
kv_b = 1.0 if "fp8" in KV_CACHE_DTYPE else 2.0
sel_budget = estimate_vram_budget(sel_preset, total_vram_gb=96.0, kv_dtype_bytes=kv_b, gpu_mem_util=GPU_MEM_UTIL)
sel_cmds = generate_rtx6000_commands(sel_preset, gpu_mem_util=GPU_MEM_UTIL)

print(f"=== Selected 96GB Serving Plan: {sel_preset.hf_id} ({KV_CACHE_DTYPE}) ===")
print(f"  Weights={sel_budget['weights_gb']:.1f} GB | Free KV={sel_budget['kv_pool_gb']:.1f} GB | Max Concurrent 4K Seqs={sel_budget['max_concurrent_seqs']:.0f}")
print("\nCopy-paste onto your RTX PRO 6000 server:")
for cname, cstr in sel_cmds.items():
    print(f"  [{cname}]\n    {cstr}")

if RUN_LIVE_HTTP_BENCH:
    print(f"\n[Live HTTP Bench] Sending 16 concurrent SSE requests to {SERVER_BASE_URL}...")
    prompts = [f"Explain Roofline bottleneck #{i} on NVIDIA Blackwell RTX PRO 6000:" for i in range(16)]
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=8) as pool:
        live_metrics = [f.result() for f in as_completed([pool.submit(send_sse_completion, i, SERVER_BASE_URL, sel_preset.hf_id, p, 96) for i, p in enumerate(prompts)])]
    print("Live Summary:", summarize_sse_run("live_rtx6000", live_metrics, time.perf_counter() - t0))
'''
        ),
        code(
            r'''
# =============================================================================
# Cell 4.2: 96GB Concurrency Heatmap, Multi-GPU VRAM Fit & Streaming Latency CDFs
# =============================================================================
plt.rcParams.update({
    "figure.facecolor": "#FAF9F6", "axes.facecolor": "#FFFFFF", "axes.edgecolor": "#CBD5E1",
    "axes.grid": True, "grid.color": "#E2E8F0", "grid.linestyle": "--", "grid.alpha": 0.7, "font.size": 10,
})

# Figure 1: RTX PRO 6000 Concurrency Heatmap + 96GB vs 80GB vs 40GB Single-Card Comparison
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.5), dpi=130)
ctx_lens = [2048, 4096, 8192, 16384, 32768]
m_list = list(MODELS_96GB.values())
heat = np.array([[estimate_vram_budget(m, 96.0, 1.0, 0.92, c)["max_concurrent_seqs"] for c in ctx_lens] for m in m_list])
im = ax1.imshow(np.log1p(heat), cmap="YlGnBu", aspect="auto")
ax1.set_xticks(np.arange(len(ctx_lens))); ax1.set_xticklabels(["2K", "4K", "8K", "16K", "32K"])
ax1.set_yticks(np.arange(len(m_list))); ax1.set_yticklabels([m.key for m in m_list], fontsize=8.8)
ax1.set_xlabel("Context Length (tokens)"); ax1.set_title("RTX PRO 6000 96GB Max Concurrent Seqs (FP8 KV)", fontsize=10.3, fontweight="bold")
ax1.grid(False)
for r in range(len(m_list)):
    for c in range(len(ctx_lens)):
        v = heat[r, c]
        ax1.text(c, r, f"{v:.0f}", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#FFFFFF" if np.log1p(v) > 3.2 else "#0F172A")

# Panel B: Free KV Cache GB across 40GB (A100-40) vs 80GB (A100/H100-80) vs 96GB (RTX PRO 6000)
comp_models = [MODELS_96GB["qwen2.5-32b-fp8"], MODELS_96GB["llama-3.3-70b-fp8"], MODELS_96GB["qwen2.5-72b-fp8"], MODELS_96GB["llama-3.3-70b-nvfp4"]]
xm = np.arange(len(comp_models))
for gi, (glbl, ggb, col) in enumerate([("A100 40GB", 40.0, "#94A3B8"), ("A100/H100 80GB", 80.0, "#F59E0B"), ("RTX PRO 6000 96GB", 96.0, "#10B981")]):
    kv_vals = [estimate_vram_budget(m, ggb, 1.0)["kv_pool_gb"] for m in comp_models]
    rects = ax2.bar(xm + (gi - 1) * 0.25, kv_vals, width=0.25, color=col, label=glbl)
    for rect, v in zip(rects, kv_vals):
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 1.2, "OOM" if v == 0 else f"{v:.0f}G", ha="center", fontsize=7.6, fontweight="bold", color="#DC2626" if v == 0 else "#0F172A")
ax2.set_xticks(xm); ax2.set_xticklabels(["32B\nFP8", "70B\nFP8", "72B\nFP8", "70B\nNVFP4"])
ax2.set_ylim(0, 62); ax2.set_ylabel("Free KV Cache VRAM Pool (GB)")
ax2.set_title("Why 96GB Wins: Single-Card Free KV Headroom", fontsize=10.5, fontweight="bold")
ax2.legend(loc="upper right", fontsize=8.3, frameon=True)
plt.tight_layout()
plt.show()

# Figure 2: Empirical CDFs of TTFT & Per-Token ITL across Serving Presets
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.4), dpi=130)
colors_t = {"vllm_baseline": "#DC2626", "vllm_chunked_512": "#2563EB", "vllm_fp8_kv_apc": "#059669"}
for lbl, (ms, _) in REF_TRACES.items():
    ttfts = np.sort([m.ttft_ms for m in ms])
    itls = np.sort([x for m in ms for x in m.itls_ms])
    ax1.plot(ttfts, np.linspace(0, 100, len(ttfts)), lw=2.2, color=colors_t[lbl], label=lbl)
    ax2.plot(itls, np.linspace(0, 100, len(itls)), lw=2.2, color=colors_t[lbl], label=lbl)

ax1.set_xlabel("TTFT (ms)"); ax1.set_ylabel("CDF (%)")
ax1.set_title("TTFT CDF Across vLLM V1 Optimizations (Ref Trace)", fontsize=10.3, fontweight="bold")
ax1.legend(loc="lower right", fontsize=8.5, frameon=True)

ax2.axvline(100.0, color="#991B1B", linestyle="--", lw=1.5, label="ITL SLA = 100 ms")
ax2.set_xlabel("Per-Token Inter-Token Latency ITL (ms)"); ax2.set_ylabel("CDF (%)")
ax2.set_title("ITL Stall CDF: Chunked Prefill Eliminates Tail", fontsize=10.3, fontweight="bold")
ax2.legend(loc="lower right", fontsize=8.5, frameon=True)
plt.tight_layout()
plt.show()
'''
        ),
        md(
            r"""
---
## 第 5 节：自动化 `assert` 显存预算与压测流水线验收
"""
        ),
        code(
            r'''
# =============================================================================
# Cell 5: Automated Self-Check Assertions
# =============================================================================
# 1. Single-card 96GB fits Qwen2.5-32B-FP8 (>50 GB free KV) & Qwen2.5-72B-FP8 (>12 GB free KV),
#    while 72B-FP8 OOMs on 80GB A100/H100 once runtime overhead + KV reserve are accounted for!
b_32_96 = estimate_vram_budget(MODELS_96GB["qwen2.5-32b-fp8"], total_vram_gb=96.0, kv_dtype_bytes=1.0)
b_72_96 = estimate_vram_budget(MODELS_96GB["qwen2.5-72b-fp8"], total_vram_gb=96.0, kv_dtype_bytes=1.0)
b_72_80 = estimate_vram_budget(MODELS_96GB["qwen2.5-72b-fp8"], total_vram_gb=80.0, kv_dtype_bytes=1.0)
b_72_bf16kv = estimate_vram_budget(MODELS_96GB["qwen2.5-72b-fp8"], total_vram_gb=96.0, kv_dtype_bytes=2.0)

assert b_32_96["kv_pool_gb"] > 50.0 and b_32_96["max_concurrent_seqs"] > 100.0
assert b_72_96["fits"] == 1.0 and b_72_96["kv_pool_gb"] > 11.0
assert b_72_96["kv_pool_gb"] > b_72_80["kv_pool_gb"] * 3.0  # 96GB gives >3x KV headroom over 80GB!
assert abs(b_72_96["max_concurrent_seqs"] / b_72_bf16kv["max_concurrent_seqs"] - 2.0) < 1e-6  # FP8 KV = exact 2x capacity!

# 2. Launch commands contain required production flags for vLLM V1 & SGLang
cmds_72 = generate_rtx6000_commands(MODELS_96GB["qwen2.5-72b-fp8"])
assert "VLLM_USE_V1=1" in cmds_72["vllm_fp8_apc_optimal"] and "--kv-cache-dtype fp8" in cmds_72["vllm_fp8_apc_optimal"]
assert "sglang.launch_server" in cmds_72["sglang_radix_lpm"] and "--kv-cache-dtype fp8_e4m3" in cmds_72["sglang_radix_lpm"]

# 3. Streaming SSE summarizer & CSV round-trip integrity
assert len(CSV_ROUNDTRIP_ROWS) == 3
by_lbl = {r["label"]: r for r in SUMMARIES}
assert by_lbl["vllm_fp8_kv_apc"]["itl_p99_ms"] < by_lbl["vllm_baseline"]["itl_p99_ms"] * 0.4
assert by_lbl["vllm_fp8_kv_apc"]["goodput_req_s"] > by_lbl["vllm_baseline"]["goodput_req_s"]

print("ALL 3 AUTOMATED RTX PRO 6000 PLAYBOOK ASSERTIONS PASSED!")
print(f"  [PASS] 96GB Qwen2.5-32B-FP8 : {b_32_96['kv_pool_gb']:.1f} GB free KV (~{b_32_96['max_concurrent_seqs']:.0f} concurrent 4K seqs)")
print(f"  [PASS] 96GB Qwen2.5-72B-FP8 : {b_72_96['kv_pool_gb']:.1f} GB free KV (~{b_72_96['max_concurrent_seqs']:.0f} seqs) vs 80GB ({b_72_80['kv_pool_gb']:.1f} GB)")
print(f"  [PASS] SSE CSV Pipeline     : 3 presets summarized & round-tripped cleanly")
'''
        ),
        md(
            r"""
### ✅ RTX PRO 6000 (96GB Blackwell) 上机实战 Checklist
- [x] **首选甜点部署**：`Qwen/Qwen2.5-32B-Instruct-FP8`（留出 **52.3 GB KV Pool**，单卡支持 **>100 路 4K 并发**！）。
- [x] **单卡旗舰模型**：`Qwen/Qwen2.5-72B-Instruct-FP8` 或 `Llama-3.3-70B-Instruct-FP4`（务必加 `--kv-cache-dtype fp8` 将 KV 并发容量翻倍！）。
- [x] **端到端压测闭环**：在服务器终端 1 启动上方生成的 vLLM V1 / SGLang 命令，在终端 2 或本 Notebook 中将 `RUN_LIVE_HTTP_BENCH = True` 即可一键生成实测 CSV 与 CDF 诊断图！
"""
        ),
    ]
    nb = make_notebook(cells, gpu_type="L4")
    save_notebook(nb, FILENAME)


if __name__ == "__main__":
    build()
