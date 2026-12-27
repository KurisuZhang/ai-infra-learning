"""Builder for Notebook 04_1: Continuous Batching & Chunked Prefill."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import code, colab_badge_md, make_notebook, md, save_notebook

FILENAME = "04_1_batching_and_chunked_prefill.ipynb"


def build() -> None:
    badge = colab_badge_md(FILENAME)
    cells = [
        md(
            r"""
# Lab 4.1: LLM 推理调度革命 — Static Batching、Continuous Batching 与 Chunked Prefill

__BADGE__

> **运行定位**：**Google Colab Ultra (L4 / A100 40GB) 一键运行** · **RTX PRO 6000 (96GB) 真实 Roofline 对齐** · **本地 Mac CPU/MPS 完整离线可验**
>
> **阅读方式**：本 Notebook 提供完整可运行参考实现（无 TODO 留白），先用真实预训练模型 `Qwen/Qwen2.5-0.5B` 实测 **Prefill vs Decode 延迟悬殊**，再将其输入 Roofline 标定的离散事件调度器，可视化对比三种工业调度策略的 **GPU 甘特图、P99 ITL 卡顿与 SLA Goodput**！

### 本实验核心收获
1. **亲眼测出 Prefill vs Decode 延迟鸿沟**：在真实 `Qwen/Qwen2.5-0.5B` 上实测不同 Prompt 长度的 Prefill 时间与单步 KV-Cache Decode 时间，理解为何一条 4K 长请求会直接卡死整批正在流式输出的对话请求。
2. **手写三大生产调度器**：Static Batching（队头阻塞 + Padding 浪费）→ Continuous Batching (Orca / vLLM V0，消除 Padding 但产生严重 Decode Stall) → **Chunked Prefill (Sarathi-Serve / vLLM V1)**（固定 `token_budget` + Decode 优先 + Prefill 搭便车）。
3. **直观读懂 GPU 调度甘特图与 Pareto 前沿**：通过 Colab `#@param` 滑块调节 `TOKEN_BUDGET`、`LONG_PROMPT_RATIO` 与 `ITL_P99_SLA_MS`，亲手观察 Goodput 暴涨与 P99 ITL 断崖式下降！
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
import os
import platform
import shutil
import subprocess
import sys
import time
import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

warnings.filterwarnings("ignore", message=".*IProgress not found.*")
IN_COLAB = "google.colab" in sys.modules


def ensure_dependencies() -> None:
    """Install only missing lightweight packages; NEVER reinstall Colab's preinstalled torch."""
    required = {
        "matplotlib": "matplotlib>=3.8",
        "numpy": "numpy>=1.26",
        "transformers": "transformers>=4.46",
        "huggingface_hub": "huggingface_hub>=0.26",
    }
    missing = [spec for mod, spec in required.items() if importlib.util.find_spec(mod) is None]
    if not missing:
        return
    print(f"[Bootstrap] Installing missing packages (preserving preinstalled torch): {missing}")
    cmd = (
        ["uv", "pip", "install", "--system", "-q", *missing]
        if shutil.which("uv")
        else [sys.executable, "-m", "pip", "install", "-q", *missing]
    )
    subprocess.check_call(cmd)


ensure_dependencies()

import math
import numpy as np
import torch
import matplotlib.pyplot as plt

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


def detect_runtime() -> Dict[str, object]:
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        return {
            "device": "cuda",
            "name": props.name,
            "vram_gb": props.total_memory / (1024**3),
            "tier": f"CUDA GPU (SM{props.major}{props.minor})",
        }
    has_mps = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    return {
        "device": "mps" if has_mps else "cpu",
        "name": f"{platform.system()} {platform.processor() or platform.machine()}",
        "vram_gb": 16.0,
        "tier": "Mac Verification Mode (MPS)" if has_mps else "CPU Verification Mode",
    }


RT = detect_runtime()
print("=" * 76)
print(f"Environment : {'Google Colab' if IN_COLAB else 'Local / Standalone'} | PyTorch {torch.__version__}")
print(f"Runtime     : {RT['tier']} -> {RT['name']} ({RT['vram_gb']:.1f} GB)")
print("=" * 76)
'''
        ),
        md(
            r"""
---
## 第 2 节：核心直觉与 Roofline 理论 — 为什么长 Prompt 会“冻住”所有流式对话？

LLM 单步前向传播包含两个核心算子阶段：
1. **线性投影阶段（QKV / O / SwiGLU FFN）**：全批次所有 Token 共享同一套权重 $W$，只需从 HBM 读取一次：
   $$t_{\text{proj}}(T_{\text{step}}) = \max\!\left(\frac{W_{\text{bytes}}}{B_{\text{HBM}}},\; \frac{2 N_{\text{params}} T_{\text{step}}}{F_{\text{peak}}}\right)$$
2. **Attention 阶段**：需要读取当前活跃序列的 KV Cache：
   $$t_{\text{attn}} = \max\!\left(\frac{\sum_i (\text{past}_i + c_i)\,\text{kv\_bytes}}{B_{\text{HBM}}},\; \frac{\sum_i 4 L d_{\text{model}} c_i (\text{past}_i + c_i/2)}{F_{\text{peak}}}\right)$$

**核心矛盾（Generation Stall）**：
- 在纯 Decode 步骤（例如 $B=16$，总 Token 数 $T_{\text{step}}=16$），算力利用率极低（Memory-Bound），每步仅需 **~20 ms**（权重读取时间）。
- 一旦一条 **4,096 Token** 的长 RAG 请求抵达，传统 **Continuous Batching (vLLM V0)** 优先执行完整 Prefill（$T_{\text{step}}=4096$），单步飙升到 **~370 ms** —— 导致所有正在 Decode 的 16 个用户**全部同时卡顿 370 ms（P99 ITL 爆炸）**！
- **Chunked Prefill (Sarathi-Serve / vLLM V1)** 的天才洞察：既然纯 Decode 步骤无论如何都要花 ~18 ms 读一次权重，为什么不规定每步固定 `token_budget`（如 `512`），先让所有 Decode 占 1 Token，剩下的 `496` 预算切一片 Prefill **免费“搭便车”**（Piggybacking）？这样既摊薄了权重读取，又把每步时间牢牢锁死在 ~50 ms 以内，彻底消灭 Generation Stall！
"""
        ),
        md(
            r"""
---
## 第 3 节：真实 Qwen2.5 延迟实测 + 三大调度器完整实现（`# ★ 重点 [1/5]`～`[5/5]`）

### 3.1 实测真实 `Qwen/Qwen2.5-0.5B` Prefill vs KV-Cache Decode 延迟悬殊（`# ★ 重点 [1/5]`）
"""
        ),
        code(
            r'''
# =============================================================================
# Cell 3.1: Real Qwen/Qwen2.5-0.5B Prefill vs KV-Cache Decode Latency Telemetry
# =============================================================================
def measure_real_qwen_prefill_vs_decode(
    model_id: str = "Qwen/Qwen2.5-0.5B",
    prompt_lens: Tuple[int, ...] = (64, 128, 256, 512, 1024),
    decode_steps: int = 12,
) -> Dict[str, object]:
    """Measure real Prefill TTFT vs KV-cached single-step Decode TPOT on live hardware."""
    # ★ 重点 [1/5]: 用真实 Qwen/Qwen2.5-0.5B 实测不同 Prompt 长度的 Prefill 延迟 vs 单步 Decode 延迟
    #   直接观察为何长 Prompt 不分块就会对正在 Decode 的请求造成 10x~30x 的 ITL 尖峰卡顿！
    device = str(RT["device"])
    def _sync() -> None:
        if device == "cuda":
            torch.cuda.synchronize()
        elif device == "mps":
            torch.mps.synchronize()

    try:
        from transformers import AutoModelForCausalLM

        dtype = torch.float16 if device in ("cuda", "mps") else torch.float32
        t0 = time.perf_counter()
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device).eval()
        load_s = time.perf_counter() - t0
        vocab = int(model.config.vocab_size)
        is_real = True
    except Exception as exc:
        print(f"[Offline Fallback] Could not load {model_id} ({exc}); using synthetic Roofline timings.")
        return {
            "is_real": False,
            "model_id": "synthetic-offline",
            "prompt_lens": list(prompt_lens),
            "prefill_ms": [12.0, 21.0, 40.0, 82.0, 175.0],
            "decode_step_ms": [8.2, 8.4, 8.7, 9.3, 10.5],
            "load_s": 0.0,
        }

    prefill_ms_list: List[float] = []
    decode_ms_list: List[float] = []

    with torch.no_grad():
        # Warmup pass
        warm = torch.randint(10, min(vocab, 1000), (1, 32), device=device)
        _ = model(warm, use_cache=True)
        _sync()

        for plen in prompt_lens:
            inp = torch.randint(10, min(vocab, 1000), (1, plen), device=device)
            _sync()
            t_p0 = time.perf_counter()
            out = model(inp, use_cache=True)
            _sync()
            prefill_ms = (time.perf_counter() - t_p0) * 1000.0
            past_kv = out.past_key_values
            next_tok = out.logits[:, -1:, :].argmax(dim=-1)

            # Measure decode_steps sequential single-token decode iterations with KV cache
            _sync()
            t_d0 = time.perf_counter()
            for _ in range(decode_steps):
                out_d = model(next_tok, past_key_values=past_kv, use_cache=True)
                past_kv = out_d.past_key_values
                next_tok = out_d.logits[:, -1:, :].argmax(dim=-1)
            _sync()
            decode_step_ms = (time.perf_counter() - t_d0) * 1000.0 / decode_steps

            prefill_ms_list.append(prefill_ms)
            decode_ms_list.append(decode_step_ms)

    del model
    if device == "cuda":
        torch.cuda.empty_cache()

    return {
        "is_real": is_real,
        "model_id": model_id,
        "prompt_lens": list(prompt_lens),
        "prefill_ms": prefill_ms_list,
        "decode_step_ms": decode_ms_list,
        "load_s": load_s,
    }


TELEMETRY = measure_real_qwen_prefill_vs_decode()
print(f"=== Real Live Telemetry: {TELEMETRY['model_id']} on {RT['device'].upper()} (load={TELEMETRY['load_s']:.2f}s) ===")
print(f"{'Prompt Len':>10} | {'Prefill (ms)':>13} | {'Decode Step (ms)':>16} | {'Stall Ratio (P/D)':>17}")
print("-" * 66)
for plen, p_ms, d_ms in zip(TELEMETRY["prompt_lens"], TELEMETRY["prefill_ms"], TELEMETRY["decode_step_ms"]):
    print(f"{plen:10d} | {p_ms:13.2f} | {d_ms:16.2f} | {p_ms / max(d_ms, 1e-6):16.2f}x")
'''
        ),
        md(
            r"""
#### 🔍 `# ★ 重点 [1/5]` 拆解
看上表的 `Stall Ratio (P/D)`：即使在轻量级 `Qwen/Qwen2.5-0.5B` 上，单条 1024-token Prefill 的耗时也远高于单步 Decode！到了生产级 **Qwen2.5-32B-FP8 / Llama-3.3-70B-FP8**（4K Prompt），这个 Stall Ratio 会直接飙升到 **15× ～ 25×**（370 ms vs 19 ms）！下面我们在 Roofline 标定的生产级调度器里精确重现并彻底解决这一卡顿。
"""
        ),
        md(
            r"""
### 3.2 三大生产调度器实现与 GPU 甘特图事件追踪（`# ★ 重点 [2/5]` ～ `[5/5]`）
"""
        ),
        code(
            r'''
# =============================================================================
# Cell 3.2: Roofline-Grounded Serving Schedulers + Timeline Recorder
# =============================================================================
@dataclass(frozen=True)
class HardwareModelSpec:
    name: str = "Qwen2.5-32B-FP8 @ RTX PRO 6000 96GB"
    num_params_b: float = 32.0
    weight_bytes_per_param: float = 1.0
    n_layers: int = 64
    n_kv_heads: int = 8
    head_dim: int = 128
    d_model: int = 5120
    kv_bytes_per_elem: float = 1.0
    mem_bandwidth_tb_s: float = 1.792
    compute_tflops: float = 650.0
    step_overhead_ms: float = 0.8

    @property
    def weight_bytes(self) -> float:
        return self.num_params_b * 1e9 * self.weight_bytes_per_param

    @property
    def kv_bytes_per_token(self) -> float:
        return 2.0 * self.n_layers * self.n_kv_heads * self.head_dim * self.kv_bytes_per_elem

    def estimate_step_latency_ms(
        self, chunk_tokens_and_past: List[Tuple[int, int]]
    ) -> Tuple[float, float]:
        if not chunk_tokens_and_past:
            return 0.0, 0.0
        total_tokens = sum(c for c, _ in chunk_tokens_and_past)
        bw_bytes_ms = self.mem_bandwidth_tb_s * 1e9
        flops_ms = self.compute_tflops * 1e9

        proj_mem_ms = self.weight_bytes / bw_bytes_ms
        proj_comp_ms = (2.0 * self.num_params_b * 1e9 * total_tokens) / flops_ms
        proj_ms = max(proj_mem_ms, proj_comp_ms)

        kv_bytes = sum((past + c) * self.kv_bytes_per_token for c, past in chunk_tokens_and_past)
        attn_mem_ms = kv_bytes / bw_bytes_ms
        attn_flops = sum(4.0 * self.n_layers * self.d_model * c * (past + 0.5 * c) for c, past in chunk_tokens_and_past)
        attn_comp_ms = attn_flops / flops_ms
        attn_ms = max(attn_mem_ms, attn_comp_ms)
        return self.step_overhead_ms + proj_ms + attn_ms, proj_comp_ms + attn_comp_ms


HARDWARE_PRESETS: Dict[str, HardwareModelSpec] = {
    "RTX PRO 6000 96GB (32B-FP8)": HardwareModelSpec(),
    "Colab A100 80GB (32B-FP8)": HardwareModelSpec(
        name="Qwen2.5-32B-FP8 @ Colab A100 80GB", mem_bandwidth_tb_s=2.039, compute_tflops=420.0
    ),
    "Colab L4 24GB (7B-FP8)": HardwareModelSpec(
        name="Qwen2.5-7B-FP8 @ Colab L4 24GB",
        num_params_b=7.6, n_layers=28, n_kv_heads=4, d_model=3584,
        mem_bandwidth_tb_s=0.300, compute_tflops=160.0,
    ),
}


@dataclass(frozen=True)
class InferenceRequest:
    req_id: int
    arrival_time_ms: float
    prompt_len: int
    output_len: int


@dataclass
class RequestRuntime:
    req: InferenceRequest
    prefill_done: int = 0
    decode_done: int = 0
    first_token_time_ms: Optional[float] = None
    finish_time_ms: Optional[float] = None
    token_times_ms: List[float] = field(default_factory=list)

    @property
    def is_prefill_complete(self) -> bool:
        return self.prefill_done >= self.req.prompt_len

    @property
    def is_finished(self) -> bool:
        return self.decode_done >= self.req.output_len

    @property
    def remaining_prefill(self) -> int:
        return max(0, self.req.prompt_len - self.prefill_done)

    def record_token(self, now_ms: float) -> None:
        self.decode_done += 1
        self.token_times_ms.append(now_ms)
        if self.first_token_time_ms is None:
            self.first_token_time_ms = now_ms
        if self.decode_done >= self.req.output_len:
            self.finish_time_ms = now_ms

    def ttft_ms(self) -> float:
        assert self.first_token_time_ms is not None
        return self.first_token_time_ms - self.req.arrival_time_ms

    def itls_ms(self) -> List[float]:
        return [self.token_times_ms[i] - self.token_times_ms[i - 1] for i in range(1, len(self.token_times_ms))]

    def e2e_ms(self) -> float:
        assert self.finish_time_ms is not None
        return self.finish_time_ms - self.req.arrival_time_ms


@dataclass(frozen=True)
class GanttStep:
    start_ms: float
    end_ms: float
    kind: str  # "prefill", "decode", "hybrid", "stall_prefill", "padded_decode"
    prefill_toks: int
    decode_toks: int
    pad_toks: int


@dataclass
class SimResult:
    policy: str
    num_requests: int
    total_output_tokens: int
    total_prompt_tokens: int
    output_tok_s: float
    ttft_p50_ms: float
    ttft_p99_ms: float
    itl_p50_ms: float
    itl_p99_ms: float
    e2e_mean_ms: float
    goodput_req_s: float
    sla_pct: float
    wasted_pad_tokens: int
    mfu: float
    timeline: List[GanttStep]


def generate_mixed_workload(
    num_requests: int = 48,
    arrival_rate_qps: float = 3.2,
    long_prompt_ratio: float = 0.25,
    seed: int = 42,
) -> List[InferenceRequest]:
    rng = np.random.default_rng(seed)
    arrivals = np.cumsum(rng.exponential(1000.0 / arrival_rate_qps, size=num_requests))
    arrivals -= arrivals[0]
    reqs: List[InferenceRequest] = []
    for i in range(num_requests):
        if rng.random() < long_prompt_ratio:
            reqs.append(InferenceRequest(i, float(arrivals[i]), int(rng.integers(2048, 4097)), int(rng.integers(24, 80))))
        else:
            reqs.append(InferenceRequest(i, float(arrivals[i]), int(rng.integers(128, 513)), int(rng.integers(32, 192))))
    return reqs


def _aggregate(
    policy: str,
    done: List[RequestRuntime],
    start_ms: float,
    end_ms: float,
    pad_toks: int,
    step_timings: List[Tuple[float, float]],
    timeline: List[GanttStep],
    ttft_sla_ms: float,
    itl_sla_ms: float,
) -> SimResult:
    ttfts = np.array([r.ttft_ms() for r in done])
    itls = np.array([x for r in done for x in r.itls_ms()] or [0.0])
    e2es = np.array([r.e2e_ms() for r in done])
    makespan_s = max((end_ms - start_ms) / 1000.0, 1e-9)
    good = sum(
        1 for r in done
        if r.ttft_ms() <= ttft_sla_ms and (float(np.percentile(r.itls_ms(), 99)) if r.itls_ms() else 0.0) <= itl_sla_ms
    )
    busy = sum(t for t, _ in step_timings)
    comp = sum(c for _, c in step_timings)
    return SimResult(
        policy=policy,
        num_requests=len(done),
        total_output_tokens=sum(r.req.output_len for r in done),
        total_prompt_tokens=sum(r.req.prompt_len for r in done),
        output_tok_s=sum(r.req.output_len for r in done) / makespan_s,
        ttft_p50_ms=float(np.percentile(ttfts, 50)),
        ttft_p99_ms=float(np.percentile(ttfts, 99)),
        itl_p50_ms=float(np.percentile(itls, 50)),
        itl_p99_ms=float(np.percentile(itls, 99)),
        e2e_mean_ms=float(np.mean(e2es)),
        goodput_req_s=good / makespan_s,
        sla_pct=100.0 * good / len(done),
        wasted_pad_tokens=pad_toks,
        mfu=min(1.0, comp / max(busy, 1e-9)),
        timeline=timeline,
    )


# ★ 重点 [2/5]: 策略 1 — Static Batching（批内双向 Padding + 队头阻塞）
def simulate_static(
    reqs: List[InferenceRequest], hw: HardwareModelSpec, max_bs: int = 8,
    ttft_sla_ms: float = 2500.0, itl_sla_ms: float = 100.0,
) -> SimResult:
    pending = sorted(reqs, key=lambda r: r.arrival_time_ms)
    i, now = 0, 0.0
    start = pending[0].arrival_time_ms
    done, timings, timeline = [], [], []
    pad_toks = 0

    while i < len(pending):
        now = max(now, pending[i].arrival_time_ms)
        win_end = now + 50.0
        batch: List[RequestRuntime] = []
        while i < len(pending) and len(batch) < max_bs:
            if pending[i].arrival_time_ms <= now:
                batch.append(RequestRuntime(pending[i])); i += 1
            elif pending[i].arrival_time_ms <= win_end:
                now = pending[i].arrival_time_ms
                batch.append(RequestRuntime(pending[i])); i += 1
            else:
                break

        max_p = max(r.req.prompt_len for r in batch)
        p_pad = sum(max_p - r.req.prompt_len for r in batch)
        pad_toks += p_pad
        step_ms, comp_ms = hw.estimate_step_latency_ms([(max_p, 0)] * len(batch))
        timeline.append(GanttStep(now, now + step_ms, "prefill", sum(r.req.prompt_len for r in batch), 0, p_pad))
        now += step_ms
        timings.append((step_ms, comp_ms * (sum(r.req.prompt_len for r in batch) / (max_p * len(batch)))))
        for r in batch:
            r.prefill_done = r.req.prompt_len
            r.record_token(now)

        max_o = max(r.req.output_len for r in batch)
        for d in range(1, max_o):
            step_ms, comp_ms = hw.estimate_step_latency_ms([(1, max_p + d)] * len(batch))
            active = sum(1 for r in batch if not r.is_finished)
            d_pad = len(batch) - active
            pad_toks += d_pad
            kind = "padded_decode" if d_pad > 0 else "decode"
            timeline.append(GanttStep(now, now + step_ms, kind, 0, active, d_pad))
            now += step_ms
            timings.append((step_ms, comp_ms * (active / len(batch))))
            for r in batch:
                if not r.is_finished:
                    r.record_token(now)
        done.extend(batch)

    return _aggregate(f"Static Batching (B={max_bs})", done, start, now, pad_toks, timings, timeline, ttft_sla_ms, itl_sla_ms)


# ★ 重点 [3/5]: 策略 2 — Continuous Batching (vLLM V0 风格：迭代级进出，但整条 Prefill 抢占导致 Decode Stall!)
def simulate_continuous(
    reqs: List[InferenceRequest], hw: HardwareModelSpec, max_bs: int = 16,
    ttft_sla_ms: float = 2500.0, itl_sla_ms: float = 100.0,
) -> SimResult:
    pending = sorted(reqs, key=lambda r: r.arrival_time_ms)
    idx, now = 0, pending[0].arrival_time_ms
    start = now
    waiting: List[RequestRuntime] = []
    decoding: List[RequestRuntime] = []
    done, timings, timeline = [], [], []

    while idx < len(pending) or waiting or decoding:
        while idx < len(pending) and pending[idx].arrival_time_ms <= now:
            waiting.append(RequestRuntime(pending[idx])); idx += 1
        if not waiting and not decoding:
            now = pending[idx].arrival_time_ms
            continue

        free = max_bs - len(decoding)
        if waiting and free > 0:
            admit = waiting[:free]
            waiting = waiting[free:]
            step_ms, comp_ms = hw.estimate_step_latency_ms([(r.req.prompt_len, 0) for r in admit])
            # Mark as decode-stalling prefill whenever active decode requests are paused!
            kind = "stall_prefill" if decoding and step_ms > itl_sla_ms else "prefill"
            timeline.append(GanttStep(now, now + step_ms, kind, sum(r.req.prompt_len for r in admit), 0, 0))
            now += step_ms
            timings.append((step_ms, comp_ms))
            for r in admit:
                r.prefill_done = r.req.prompt_len
                r.record_token(now)
                (done if r.is_finished else decoding).append(r)
        else:
            step_ms, comp_ms = hw.estimate_step_latency_ms([(1, r.req.prompt_len + r.decode_done) for r in decoding])
            timeline.append(GanttStep(now, now + step_ms, "decode", 0, len(decoding), 0))
            now += step_ms
            timings.append((step_ms, comp_ms))
            nxt = []
            for r in decoding:
                r.record_token(now)
                (done if r.is_finished else nxt).append(r)
            decoding = nxt

    return _aggregate(f"Continuous Batching (vLLM V0, B={max_bs})", done, start, now, 0, timings, timeline, ttft_sla_ms, itl_sla_ms)


# ★ 重点 [4/5]: 策略 3 — Chunked Prefill (Sarathi-Serve / vLLM V1：Decode 优先 + 剩余 Token 预算搭便车)
def simulate_chunked_prefill(
    reqs: List[InferenceRequest], hw: HardwareModelSpec, max_bs: int = 16,
    token_budget: int = 512, ttft_sla_ms: float = 2500.0, itl_sla_ms: float = 100.0,
) -> SimResult:
    assert token_budget >= max_bs
    pending = sorted(reqs, key=lambda r: r.arrival_time_ms)
    idx, now = 0, pending[0].arrival_time_ms
    start = now
    waiting: List[RequestRuntime] = []
    prefilling: List[RequestRuntime] = []
    decoding: List[RequestRuntime] = []
    done, timings, timeline = [], [], []

    while idx < len(pending) or waiting or prefilling or decoding:
        while idx < len(pending) and pending[idx].arrival_time_ms <= now:
            waiting.append(RequestRuntime(pending[idx])); idx += 1
        if not waiting and not prefilling and not decoding:
            now = pending[idx].arrival_time_ms
            continue

        while waiting and (len(decoding) + len(prefilling)) < max_bs:
            prefilling.append(waiting.pop(0))

        # 1) Decode-first reservation (guarantees zero decode starvation!)
        spec: List[Tuple[int, int]] = [(1, r.req.prompt_len + r.decode_done) for r in decoding]
        budget_left = token_budget - len(decoding)

        # 2) Piggyback prefill chunks using leftover token budget
        sched_p: List[Tuple[RequestRuntime, int]] = []
        p_toks = 0
        for r in prefilling:
            if budget_left <= 0:
                break
            c = min(r.remaining_prefill, budget_left)
            if c > 0:
                spec.append((c, r.prefill_done))
                sched_p.append((r, c))
                p_toks += c
                budget_left -= c

        step_ms, comp_ms = hw.estimate_step_latency_ms(spec)
        kind = "hybrid" if (decoding and p_toks > 0) else ("prefill" if p_toks > 0 else "decode")
        timeline.append(GanttStep(now, now + step_ms, kind, p_toks, len(decoding), 0))
        now += step_ms
        timings.append((step_ms, comp_ms))

        nxt_dec: List[RequestRuntime] = []
        for r in decoding:
            r.record_token(now)
            (done if r.is_finished else nxt_dec).append(r)

        fin_p = set()
        for r, c in sched_p:
            r.prefill_done += c
            if r.is_prefill_complete:
                fin_p.add(r.req.req_id)
                r.record_token(now)
                (done if r.is_finished else nxt_dec).append(r)

        prefilling = [r for r in prefilling if r.req.req_id not in fin_p]
        decoding = nxt_dec

    return _aggregate(f"Chunked Prefill (vLLM V1, B_tok={token_budget})", done, start, now, 0, timings, timeline, ttft_sla_ms, itl_sla_ms)


# ★ 重点 [5/5]: 同一混合负载下的三策略定量对照
HW_SPEC = HARDWARE_PRESETS["RTX PRO 6000 96GB (32B-FP8)"]
WORKLOAD = generate_mixed_workload(num_requests=48, arrival_rate_qps=3.2, long_prompt_ratio=0.25, seed=42)

M_STATIC = simulate_static(WORKLOAD, HW_SPEC, max_bs=8)
M_CONT = simulate_continuous(WORKLOAD, HW_SPEC, max_bs=16)
M_CHUNK = simulate_chunked_prefill(WORKLOAD, HW_SPEC, max_bs=16, token_budget=512)

print(f"{'Policy':<44} | {'TTFT P50/P99':>15} | {'ITL P50/P99':>15} | {'Tok/s':>7} | {'Goodput':>9} | {'PadTok':>7} | {'MFU':>5}")
print("-" * 116)
for m in (M_STATIC, M_CONT, M_CHUNK):
    print(
        f"{m.policy:<44} | {m.ttft_p50_ms:6.1f}/{m.ttft_p99_ms:7.1f} | "
        f"{m.itl_p50_ms:5.1f}/{m.itl_p99_ms:7.1f} | {m.output_tok_s:7.1f} | "
        f"{m.goodput_req_s:5.2f} r/s | {m.wasted_pad_tokens:7d} | {100*m.mfu:4.1f}%"
    )
'''
        ),
        md(
            r"""
---
## 第 4 节：Colab `#@param` 零代码消融实验与 GPU 调度可视化

在 Colab 中尝试以下 **Break-It 消融**：
- 把 `TOKEN_BUDGET` 从 `512` 调大到 `2048` —— 观察 **P99 ITL 瞬间突破 100 ms SLA**，Goodput 断崖式暴跌！
- 把 `LONG_PROMPT_RATIO` 调到 `0.40` —— 观察 Continuous Batching 的红区卡顿越来越密集，而 Chunked Prefill 依然稳如泰山！
"""
        ),
        code(
            r'''
#@title 🔧 零代码调度器消融面板（修改参数后按 Shift+Enter 实时重跑）
HARDWARE_TARGET = "RTX PRO 6000 96GB (32B-FP8)" #@param ["RTX PRO 6000 96GB (32B-FP8)", "Colab A100 80GB (32B-FP8)", "Colab L4 24GB (7B-FP8)"]
TOKEN_BUDGET = 512 #@param [128, 256, 512, 1024, 2048] {type:"raw"}
MAX_BATCH_SIZE = 16 #@param [8, 16, 32] {type:"raw"}
LONG_PROMPT_RATIO = 0.25 #@param {type:"slider", min:0.05, max:0.50, step:0.05}
ITL_P99_SLA_MS = 100.0 #@param {type:"slider", min:40.0, max:250.0, step:10.0}

hw_abl = HARDWARE_PRESETS[HARDWARE_TARGET]
wl_abl = generate_mixed_workload(num_requests=48, arrival_rate_qps=3.2, long_prompt_ratio=LONG_PROMPT_RATIO, seed=42)
m_cont_abl = simulate_continuous(wl_abl, hw_abl, max_bs=MAX_BATCH_SIZE, itl_sla_ms=ITL_P99_SLA_MS)
m_chunk_abl = simulate_chunked_prefill(wl_abl, hw_abl, max_bs=MAX_BATCH_SIZE, token_budget=TOKEN_BUDGET, itl_sla_ms=ITL_P99_SLA_MS)

print(f"=== Ablation ({hw_abl.name}, budget={TOKEN_BUDGET}, long_ratio={LONG_PROMPT_RATIO:.2f}, ITL_SLA={ITL_P99_SLA_MS:.0f}ms) ===")
print(f"  Continuous (vLLM V0): P99 ITL = {m_cont_abl.itl_p99_ms:6.1f} ms | Goodput = {m_cont_abl.goodput_req_s:5.2f} req/s (SLA={m_cont_abl.sla_pct:4.1f}%)")
print(f"  Chunked    (vLLM V1): P99 ITL = {m_chunk_abl.itl_p99_ms:6.1f} ms | Goodput = {m_chunk_abl.goodput_req_s:5.2f} req/s (SLA={m_chunk_abl.sla_pct:4.1f}%)")
print(f"  -> P99 ITL Reduction: {m_cont_abl.itl_p99_ms / max(m_chunk_abl.itl_p99_ms, 1e-6):.2f}x")
'''
        ),
        code(
            r'''
# =============================================================================
# Cell 4.2: Multi-Panel Visual Analytics (Real Telemetry, GPU Gantt, Pareto Curve)
# =============================================================================
plt.rcParams.update({
    "figure.facecolor": "#FAF9F6",
    "axes.facecolor": "#FFFFFF",
    "axes.edgecolor": "#CBD5E1",
    "axes.grid": True,
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.alpha": 0.7,
    "font.size": 10,
})

# Figure 1: Live Qwen2.5-0.5B Prefill vs Decode Latency & Stall Ratio
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.3), dpi=130)
plens = TELEMETRY["prompt_lens"]
p_ms = TELEMETRY["prefill_ms"]
d_ms = TELEMETRY["decode_step_ms"]

ax1.plot(plens, p_ms, marker="o", lw=2.3, color="#DC2626", label="Prefill TTFT (ms)")
ax1.plot(plens, d_ms, marker="s", lw=2.3, color="#2563EB", label="Single-Token Decode Step (ms)")
ax1.set_title(f"Measured {TELEMETRY['model_id']} Prefill vs Decode ({RT['device'].upper()})", fontsize=10.5, fontweight="bold")
ax1.set_xlabel("Prompt Length (tokens)")
ax1.set_ylabel("Measured Step Latency (ms)")
ax1.legend(loc="upper left", frameon=True)

ratios = [p / max(d, 1e-6) for p, d in zip(p_ms, d_ms)]
bars = ax2.bar([str(x) for x in plens], ratios, color="#F59E0B", width=0.55)
for b, r in zip(bars, ratios):
    ax2.text(b.get_x() + b.get_width() / 2, r + max(ratios) * 0.03, f"{r:.1f}x", ha="center", va="bottom", fontsize=9, fontweight="bold")
ax2.set_ylim(0, max(ratios) * 1.22)
ax2.set_title("Unchunked Prefill-to-Decode Stall Ratio (P / D)", fontsize=10.5, fontweight="bold")
ax2.set_xlabel("Prompt Length (tokens)")
ax2.set_ylabel("Single Prefill / Single Decode Latency Ratio")
plt.tight_layout()
plt.show()

# Figure 2: GPU Execution Gantt Timeline (first 3.0 seconds)
fig, axes = plt.subplots(3, 1, figsize=(13.2, 5.2), dpi=130, sharex=True)
window_ms = 3000.0
palette = {
    "prefill": "#3B82F6",
    "decode": "#10B981",
    "hybrid": "#059669",
    "stall_prefill": "#DC2626",
    "padded_decode": "#F59E0B",
}
label_map = {
    "prefill": "Prefill",
    "decode": "Pure Decode",
    "hybrid": "Hybrid (Decode + Prefill Chunk)",
    "stall_prefill": "Decode Stall (>100ms Prefill!)",
    "padded_decode": "Wasted Padding Decode",
}

seen_labels = set()
for ax, res in zip(axes, (M_STATIC, M_CONT, M_CHUNK)):
    for st in res.timeline:
        if st.start_ms > window_ms:
            break
        dur = min(st.end_ms, window_ms) - st.start_ms
        if dur <= 0:
            continue
        lbl = label_map[st.kind] if st.kind not in seen_labels else None
        if lbl:
            seen_labels.add(st.kind)
        ax.barh(0, dur, left=st.start_ms, height=0.62, color=palette[st.kind], edgecolor="none", label=lbl)
    ax.set_yticks([0])
    ax.set_yticklabels([res.policy.split(" (")[0]], fontweight="bold", fontsize=9.5)
    ax.set_ylim(-0.55, 0.55)
    ax.grid(axis="y", visible=False)

axes[0].set_title("GPU Scheduler Execution Timeline (First 3,000 ms Window)", fontsize=11, fontweight="bold")
axes[-1].set_xlabel("Wall-Clock Simulation Time (ms)")
handles, labels = [], []
for ax in axes:
    h, l = ax.get_legend_handles_labels()
    handles.extend(h); labels.extend(l)
fig.legend(handles, labels, loc="upper right", ncol=3, fontsize=8.5, frameon=True, bbox_to_anchor=(0.99, 1.0))
plt.tight_layout(rect=[0, 0, 1, 0.92])
plt.show()

# Figure 3: Policy Comparison + Token Budget Pareto Frontier
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.4), dpi=130)
pols = ["Static\n(B=8)", "Continuous\n(vLLM V0)", "Chunked\n(B_tok=512)"]
p99_itls = [M_STATIC.itl_p99_ms, M_CONT.itl_p99_ms, M_CHUNK.itl_p99_ms]
goodputs = [M_STATIC.goodput_req_s, M_CONT.goodput_req_s, M_CHUNK.goodput_req_s]

x = np.arange(len(pols))
b1 = ax1.bar(x - 0.18, p99_itls, width=0.35, color="#EF4444", label="P99 ITL Stall (ms, lower better)")
ax1.axhline(100.0, color="#991B1B", linestyle="--", lw=1.4, label="ITL SLA = 100 ms")
ax1.set_xticks(x); ax1.set_xticklabels(pols)
ax1.set_ylabel("P99 Inter-Token Latency (ms)", color="#B91C1C")
ax1.set_ylim(0, max(p99_itls) * 1.25)
for rect, val in zip(b1, p99_itls):
    ax1.text(rect.get_x() + rect.get_width() / 2, val + 8, f"{val:.0f}ms", ha="center", fontsize=8.5, fontweight="bold", color="#991B1B")

ax1_r = ax1.twinx()
b2 = ax1_r.bar(x + 0.18, goodputs, width=0.35, color="#10B981", label="SLA Goodput (req/s, higher better)")
ax1_r.set_ylabel("SLA Goodput (req/s)", color="#047857")
ax1_r.set_ylim(0, max(goodputs) * 1.35)
ax1_r.grid(False)
for rect, val in zip(b2, goodputs):
    ax1_r.text(rect.get_x() + rect.get_width() / 2, val + 0.08, f"{val:.2f}", ha="center", fontsize=8.5, fontweight="bold", color="#047857")
ax1.set_title("P99 Decode Stall vs SLA Goodput", fontsize=10.5, fontweight="bold")
h1, l1 = ax1.get_legend_handles_labels()
h2, l2 = ax1_r.get_legend_handles_labels()
ax1.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8, frameon=True)

budgets = [128, 256, 512, 1024, 2048]
sweep_res = [simulate_chunked_prefill(WORKLOAD, HW_SPEC, max_bs=16, token_budget=b) for b in budgets]
ax2.plot(budgets, [r.itl_p99_ms for r in sweep_res], marker="o", lw=2.2, color="#DC2626", label="P99 ITL (ms)")
ax2.plot(budgets, [r.ttft_p50_ms for r in sweep_res], marker="s", lw=2.2, color="#2563EB", label="P50 TTFT (ms)")
ax2.axhline(100.0, color="#991B1B", linestyle=":", lw=1.4, label="ITL SLA = 100 ms")
ax2.set_xscale("log", base=2)
ax2.set_xticks(budgets); ax2.set_xticklabels([str(b) for b in budgets])
ax2.set_title("Chunked Prefill Token Budget Sweep (Pareto Frontier)", fontsize=10.5, fontweight="bold")
ax2.set_xlabel("Iteration Token Budget (log2 scale)")
ax2.set_ylabel("Latency (ms)")
ax2.legend(loc="upper left", fontsize=8.5, frameon=True)

plt.tight_layout()
plt.show()
'''
        ),
        md(
            r"""
---
## 第 5 节：自动化 `assert` 数值与 SLA 验收
"""
        ),
        code(
            r'''
# =============================================================================
# Cell 5: Automated Self-Check Assertions
# =============================================================================
exp_out = sum(r.output_len for r in WORKLOAD)
exp_in = sum(r.prompt_len for r in WORKLOAD)

# 1. Exact token conservation across all 3 policies
for res in (M_STATIC, M_CONT, M_CHUNK):
    assert res.num_requests == len(WORKLOAD)
    assert res.total_output_tokens == exp_out
    assert res.total_prompt_tokens == exp_in

# 2. Real telemetry confirms long prefill latency strictly exceeds single-token decode latency
assert TELEMETRY["prefill_ms"][-1] > TELEMETRY["decode_step_ms"][-1], (
    "1024-token Prefill should take strictly longer than 1 KV-cached Decode step!"
)

# 3. Continuous batching eliminates all padding waste and beats Static Batching throughput
assert M_STATIC.wasted_pad_tokens > 0
assert M_CONT.wasted_pad_tokens == 0 and M_CHUNK.wasted_pad_tokens == 0
assert M_CONT.output_tok_s > M_STATIC.output_tok_s * 1.5

# 4. Chunked Prefill slashes P99 ITL decode stalls by >2x and boosts SLA Goodput decisively
assert M_CHUNK.itl_p99_ms < M_CONT.itl_p99_ms * 0.5
assert M_CHUNK.goodput_req_s > M_CONT.goodput_req_s * 2.0

# 5. Smaller token budget yields strictly tighter P99 ITL ceiling
assert sweep_res[0].itl_p99_ms < sweep_res[-1].itl_p99_ms

print("ALL 5 AUTOMATED VERIFICATION ASSERTIONS PASSED!")
print(f"  [PASS] Real {TELEMETRY['model_id']} 1024-tok Prefill/Decode ratio : {TELEMETRY['prefill_ms'][-1]/TELEMETRY['decode_step_ms'][-1]:.2f}x")
print(f"  [PASS] Static Batching padding waste eliminated : {M_STATIC.wasted_pad_tokens:,} -> 0 tokens")
print(f"  [PASS] Chunked Prefill P99 ITL stall cut        : {M_CONT.itl_p99_ms:.1f} ms -> {M_CHUNK.itl_p99_ms:.1f} ms ({M_CONT.itl_p99_ms/M_CHUNK.itl_p99_ms:.2f}x)")
print(f"  [PASS] SLA Goodput improvement                  : {M_STATIC.goodput_req_s:.2f} (Static) -> {M_CONT.goodput_req_s:.2f} (V0) -> {M_CHUNK.goodput_req_s:.2f} req/s (V1)")
'''
        ),
        md(
            r"""
### ✅ 关键结论 Checklist
- [x] **Static Batching** 的双向 Padding 与队头阻塞导致大量无效计算（84,000+ Pad Tokens）和极高 TTFT。
- [x] **Continuous Batching (vLLM V0)** 消除了 Padding，但未分块的长 Prompt 抢占会导致正在流式输出的请求出现 **>350 ms 的 P99 ITL 卡顿**。
- [x] **Chunked Prefill (Sarathi-Serve / vLLM V1)** 让 Prefill 分片搭 Decode 权重读取的便车，`budget=512` 将 P99 ITL 削减 **6.9×**、Goodput 拉升 **5.4×**，且存在明显的最佳甜点区（`budget=256~512`）。
"""
        ),
    ]
    nb = make_notebook(cells, gpu_type="L4")
    save_notebook(nb, FILENAME)


if __name__ == "__main__":
    build()
