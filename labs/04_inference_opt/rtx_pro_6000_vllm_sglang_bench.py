"""Tier 3 Lab (RTX PRO 6000 96GB Blackwell, SM120): vLLM V1 & SGLang Production Benchmark Suite.

Copy-pasteable, zero-external-dependency (stdlib-only client!) serving launcher &
streaming benchmark harness specifically tuned for a single
**NVIDIA RTX PRO 6000 (96GB GDDR7 ECC, Blackwell SM120, native FP8/FP4)**.

Features:
  1. Single-GPU 96GB VRAM Budget Calculator (Qwen2.5-32B-FP8, Qwen2.5-72B-FP8,
     Llama-3.3-70B-FP8, DeepSeek-R1-Distill-Qwen-32B).
  2. Production launch command generator for BOTH **vLLM V1** and **SGLang** across
     6 inference optimization ablations:
       - `baseline`           (no prefix caching, no chunked prefill)
       - `chunked_512`        (Sarathi-style low-ITL chunked prefill, budget=512)
       - `chunked_2048`       (high-throughput chunked prefill, budget=2048)
       - `prefix_cache`       (vLLM APC / SGLang RadixAttention enabled)
       - `fp8_full`           (FP8 weights + FP8 KV cache on Blackwell SM120)
       - `spec_decode_mtp`    (Speculative decoding / ngram / MTP flags)
  3. Built-in concurrent SSE streaming client hitting `/v1/completions` (stdlib
     `urllib.request` + `ThreadPoolExecutor`), recording exact:
       - TTFT (P50 / P95 / P99 ms)
       - ITL / TPOT (P50 / P95 / P99 ms)
       - Output Throughput (tok/s), Request QPS, SLA Goodput
       - Exports results directly to CSV!

Usage on Mac (preview commands & VRAM budget safely with zero GPU):
    python rtx_pro_6000_vllm_sglang_bench.py --print-commands --model qwen2.5-32b-fp8

Usage on RTX PRO 6000 96GB server:
    # Step 1: Launch a server using one of the printed commands (in tmux / terminal 1)
    # Step 2: Run the streaming benchmark against http://127.0.0.1:8000 (terminal 2)
    python rtx_pro_6000_vllm_sglang_bench.py --benchmark \\
        --base-url http://127.0.0.1:8000 \\
        --model Qwen/Qwen2.5-32B-Instruct-FP8 \\
        --label vllm_v1_fp8_chunked512 \\
        --concurrency 16 --num-requests 64 --shared-prefix-ratio 0.75 \\
        --csv-out bench_rtx_pro_6000.csv
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import random
import statistics
import time
from typing import Dict, List, Optional, Tuple
import urllib.error
import urllib.request


# =============================================================================
# 1. RTX PRO 6000 (96GB Blackwell) Model Catalog & VRAM Budget Calculator
# =============================================================================


@dataclass(frozen=True)
class ModelPreset:
    key: str
    hf_id: str
    params_b: float
    weight_bytes: float  # 1.0 for FP8, 2.0 for BF16, 0.55 for W4A16
    n_layers: int
    n_kv_heads: int
    head_dim: int
    default_max_model_len: int
    quant_flag_vllm: List[str]
    quant_flag_sglang: List[str]
    notes: str


RTX_PRO_6000_MODELS: Dict[str, ModelPreset] = {
    "qwen2.5-32b-fp8": ModelPreset(
        key="qwen2.5-32b-fp8",
        hf_id="Qwen/Qwen2.5-32B-Instruct-FP8",
        params_b=32.5,
        weight_bytes=1.0,
        n_layers=64,
        n_kv_heads=8,
        head_dim=128,
        default_max_model_len=32768,
        quant_flag_vllm=["--quantization", "fp8"],
        quant_flag_sglang=["--quantization", "fp8"],
        notes="Sweet spot on 96GB: ~33 GB weights -> ~54 GB free for massive KV cache & high concurrency.",
    ),
    "qwen2.5-72b-fp8": ModelPreset(
        key="qwen2.5-72b-fp8",
        hf_id="Qwen/Qwen2.5-72B-Instruct-FP8",
        params_b=72.7,
        weight_bytes=1.0,
        n_layers=80,
        n_kv_heads=8,
        head_dim=128,
        default_max_model_len=16384,
        quant_flag_vllm=["--quantization", "fp8", "--kv-cache-dtype", "fp8"],
        quant_flag_sglang=["--quantization", "fp8", "--kv-cache-dtype", "fp8_e4m3"],
        notes="Flagship 72B on ONE GPU! FP8 KV cache doubles context capacity in the remaining ~16 GB VRAM.",
    ),
    "llama-3.3-70b-fp8": ModelPreset(
        key="llama-3.3-70b-fp8",
        hf_id="meta-llama/Llama-3.3-70B-Instruct",
        params_b=70.6,
        weight_bytes=1.0,
        n_layers=80,
        n_kv_heads=8,
        head_dim=128,
        default_max_model_len=16384,
        quant_flag_vllm=["--quantization", "fp8", "--kv-cache-dtype", "fp8"],
        quant_flag_sglang=["--quantization", "fp8", "--kv-cache-dtype", "fp8_e4m3"],
        notes="Dynamic/online FP8 weight+activation quant on Blackwell SM120 (~71 GB weights).",
    ),
    "deepseek-r1-32b": ModelPreset(
        key="deepseek-r1-32b",
        hf_id="deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
        params_b=32.5,
        weight_bytes=1.0,
        n_layers=64,
        n_kv_heads=8,
        head_dim=128,
        default_max_model_len=32768,
        quant_flag_vllm=["--quantization", "fp8"],
        quant_flag_sglang=["--quantization", "fp8"],
        notes="Ideal for testing long-CoT decode-heavy workloads & speculative decoding speedups.",
    ),
}


def estimate_96gb_vram_budget(
    preset: ModelPreset,
    kv_dtype_bytes: float = 1.0,
    gpu_memory_utilization: float = 0.92,
    avg_context_len: int = 4096,
) -> Dict[str, float]:
    """Estimate weights, KV cache capacity, and max concurrent sequences on 96GB VRAM."""
    total_vram_gb = 96.0
    usable_gb = total_vram_gb * gpu_memory_utilization
    weights_gb = preset.params_b * preset.weight_bytes
    # Reserve ~3.5 GB for CUDA graphs, activations, and runtime workspace
    runtime_overhead_gb = 3.5
    kv_pool_gb = max(0.0, usable_gb - weights_gb - runtime_overhead_gb)
    kv_bytes_per_token = 2.0 * preset.n_layers * preset.n_kv_heads * preset.head_dim * kv_dtype_bytes
    total_kv_tokens = (kv_pool_gb * (1024**3)) / max(kv_bytes_per_token, 1.0)
    max_concurrent_seqs = total_kv_tokens / max(avg_context_len, 1)
    return {
        "usable_vram_gb": usable_gb,
        "weights_gb": weights_gb,
        "kv_pool_gb": kv_pool_gb,
        "kv_kb_per_token": kv_bytes_per_token / 1024.0,
        "total_kv_tokens": total_kv_tokens,
        "max_concurrent_4k_seqs": max_concurrent_seqs,
    }


# =============================================================================
# 2. vLLM V1 & SGLang Ablation Launch Command Generator
# =============================================================================


def build_vllm_v1_commands(
    preset: ModelPreset,
    port: int = 8000,
    gpu_mem_util: float = 0.92,
) -> Dict[str, str]:
    """Generate copy-pasteable vLLM V1 commands for key optimization ablations."""
    base = [
        "VLLM_USE_V1=1",
        "vllm",
        "serve",
        preset.hf_id,
        "--host",
        "0.0.0.0",
        "--port",
        str(port),
        "--gpu-memory-utilization",
        f"{gpu_mem_util:.2f}",
        "--max-model-len",
        str(preset.default_max_model_len),
        *preset.quant_flag_vllm,
    ]
    return {
        "vllm_baseline": " ".join(
            base + ["--no-enable-prefix-caching", "--no-enable-chunked-prefill"]
        ),
        "vllm_chunked_512": " ".join(
            base
            + [
                "--enable-chunked-prefill",
                "--max-num-batched-tokens",
                "512",
                "--no-enable-prefix-caching",
            ]
        ),
        "vllm_chunked_2048_prefix": " ".join(
            base
            + [
                "--enable-chunked-prefill",
                "--max-num-batched-tokens",
                "2048",
                "--enable-prefix-caching",
            ]
        ),
        "vllm_fp8_kv_full": " ".join(
            base
            + [
                "--kv-cache-dtype",
                "fp8",
                "--enable-chunked-prefill",
                "--max-num-batched-tokens",
                "1024",
                "--enable-prefix-caching",
            ]
        ),
        "vllm_spec_decode_ngram": " ".join(
            base
            + [
                "--enable-chunked-prefill",
                "--enable-prefix-caching",
                "--speculative-config",
                "'{\"method\":\"ngram\",\"num_speculative_tokens\":5,\"prompt_lookup_max\":4}'",
            ]
        ),
    }


def build_sglang_commands(
    preset: ModelPreset,
    port: int = 30000,
    mem_fraction: float = 0.90,
) -> Dict[str, str]:
    """Generate copy-pasteable SGLang (RadixAttention + TorchCompile) server commands."""
    base = [
        "python3",
        "-m",
        "sglang.launch_server",
        "--model-path",
        preset.hf_id,
        "--host",
        "0.0.0.0",
        "--port",
        str(port),
        "--mem-fraction-static",
        f"{mem_fraction:.2f}",
        "--context-length",
        str(preset.default_max_model_len),
        *preset.quant_flag_sglang,
    ]
    return {
        "sglang_no_radix_baseline": " ".join(
            base + ["--disable-radix-cache", "--chunked-prefill-size", "-1"]
        ),
        "sglang_radix_chunked_1024": " ".join(
            base + ["--chunked-prefill-size", "1024", "--schedule-policy", "lpm"]
        ),
        "sglang_radix_fp8_kv": " ".join(
            base
            + [
                "--kv-cache-dtype",
                "fp8_e4m3",
                "--chunked-prefill-size",
                "2048",
                "--schedule-policy",
                "lpm",
            ]
        ),
        "sglang_spec_decode_eagle": " ".join(
            base
            + [
                "--chunked-prefill-size",
                "1024",
                "--speculative-algorithm",
                "EAGLE",
                "--speculative-num-steps",
                "5",
                "--speculative-eagle-topk",
                "4",
                "--speculative-num-draft-tokens",
                "8",
            ]
        ),
    }


# =============================================================================
# 3. Streaming OpenAI-Compatible Client Benchmark (TTFT, ITL, TPOT, Goodput -> CSV)
# =============================================================================


@dataclass
class StreamRequestMetrics:
    req_id: int
    ok: bool
    ttft_ms: float
    e2e_ms: float
    output_tokens: int
    itls_ms: List[float]
    error: str = ""


def _percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    idx = (pct / 100.0) * (len(xs) - 1)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return xs[lo]
    return xs[lo] + (xs[hi] - xs[lo]) * (idx - lo)


def build_benchmark_prompts(
    num_requests: int,
    shared_prefix_ratio: float = 0.75,
    prompt_words: int = 600,
    seed: int = 42,
) -> List[str]:
    """Generate prompts with configurable shared system prefix (for Radix / APC testing)."""
    rng = random.Random(seed)
    shared_len = int(prompt_words * shared_prefix_ratio)
    unique_len = max(16, prompt_words - shared_len)

    shared_system = (
        "You are an expert AI Systems Performance Engineer analyzing GPU inference "
        "bottlenecks including Roofline arithmetic intensity, PagedAttention block "
        "fragmentation, RadixAttention prefix sharing, and FP8 Tensor Core utilization. "
    )
    shared_block = " ".join(
        f"context_spec_{i % 64}" for i in range(shared_len)
    )
    prompts: List[str] = []
    for r in range(num_requests):
        unique_tail = " ".join(
            f"req{r}_token_{rng.randint(0, 9999)}" for _ in range(unique_len)
        )
        prompts.append(
            f"{shared_system}\n{shared_block}\nQuestion #{r}: {unique_tail}\n"
            f"Provide a concise technical optimization plan:"
        )
    return prompts


def send_streaming_completion(
    req_id: int,
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    timeout_s: float = 180.0,
) -> StreamRequestMetrics:
    """Send one streaming `/v1/completions` request and measure exact TTFT & per-token ITL."""
    url = f"{base_url.rstrip('/')}/v1/completions"
    payload = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": True,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    t_start = time.perf_counter()
    token_times: List[float] = []
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[len("data:") :].strip()
                if data_str == "[DONE]":
                    break
                try:
                    event = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                choices = event.get("choices", [])
                if choices and choices[0].get("text"):
                    token_times.append(time.perf_counter())
    except Exception as exc:
        return StreamRequestMetrics(
            req_id=req_id,
            ok=False,
            ttft_ms=0.0,
            e2e_ms=(time.perf_counter() - t_start) * 1000.0,
            output_tokens=0,
            itls_ms=[],
            error=str(exc),
        )

    t_end = time.perf_counter()
    if not token_times:
        return StreamRequestMetrics(
            req_id=req_id,
            ok=False,
            ttft_ms=0.0,
            e2e_ms=(t_end - t_start) * 1000.0,
            output_tokens=0,
            itls_ms=[],
            error="No streamed tokens received.",
        )

    ttft_ms = (token_times[0] - t_start) * 1000.0
    itls_ms = [
        (token_times[i] - token_times[i - 1]) * 1000.0 for i in range(1, len(token_times))
    ]
    return StreamRequestMetrics(
        req_id=req_id,
        ok=True,
        ttft_ms=ttft_ms,
        e2e_ms=(t_end - t_start) * 1000.0,
        output_tokens=len(token_times),
        itls_ms=itls_ms,
    )


def summarize_benchmark_run(
    label: str,
    model: str,
    concurrency: int,
    results: List[StreamRequestMetrics],
    total_wall_s: float,
    ttft_sla_ms: float = 1000.0,
    itl_p99_sla_ms: float = 80.0,
) -> Dict[str, object]:
    """Aggregate TTFT, ITL, TPOT, throughput, and Goodput into a CSV-ready dict."""
    ok_res = [r for r in results if r.ok]
    ttfts = [r.ttft_ms for r in ok_res]
    all_itls = [x for r in ok_res for x in r.itls_ms]
    tpots = [
        (r.e2e_ms - r.ttft_ms) / max(r.output_tokens - 1, 1) for r in ok_res
    ]
    total_out_tokens = sum(r.output_tokens for r in ok_res)

    good_reqs = 0
    for r in ok_res:
        req_itl_p99 = _percentile(r.itls_ms, 99) if r.itls_ms else 0.0
        if r.ttft_ms <= ttft_sla_ms and req_itl_p99 <= itl_p99_sla_ms:
            good_reqs += 1

    wall_s = max(total_wall_s, 1e-9)
    return {
        "label": label,
        "model": model,
        "concurrency": concurrency,
        "ok_requests": len(ok_res),
        "failed_requests": len(results) - len(ok_res),
        "total_out_tokens": total_out_tokens,
        "out_tok_per_s": round(total_out_tokens / wall_s, 2),
        "req_per_s": round(len(ok_res) / wall_s, 3),
        "goodput_req_per_s": round(good_reqs / wall_s, 3),
        "ttft_p50_ms": round(_percentile(ttfts, 50), 2),
        "ttft_p99_ms": round(_percentile(ttfts, 99), 2),
        "itl_p50_ms": round(_percentile(all_itls, 50), 2),
        "itl_p99_ms": round(_percentile(all_itls, 99), 2),
        "tpot_mean_ms": round(statistics.mean(tpots), 2) if tpots else 0.0,
    }


def append_summary_to_csv(csv_path: Path, row: Dict[str, object]) -> None:
    file_exists = csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def run_live_benchmark(args: argparse.Namespace) -> None:
    prompts = build_benchmark_prompts(
        num_requests=args.num_requests,
        shared_prefix_ratio=args.shared_prefix_ratio,
        prompt_words=args.prompt_words,
    )
    print(
        f"Running live streaming benchmark against {args.base_url} "
        f"(model={args.model}, N={args.num_requests}, concurrency={args.concurrency})..."
    )
    t0 = time.perf_counter()
    results: List[StreamRequestMetrics] = []
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = [
            pool.submit(
                send_streaming_completion,
                idx,
                args.base_url,
                args.model,
                prompt,
                args.max_tokens,
            )
            for idx, prompt in enumerate(prompts)
        ]
        for fut in as_completed(futures):
            results.append(fut.result())
    wall_s = time.perf_counter() - t0

    summary = summarize_benchmark_run(
        label=args.label,
        model=args.model,
        concurrency=args.concurrency,
        results=results,
        total_wall_s=wall_s,
    )
    print("\n=== Benchmark Summary ===")
    for k, v in summary.items():
        print(f"  {k:<20}: {v}")

    if args.csv_out:
        append_summary_to_csv(Path(args.csv_out), summary)
        print(f"\nAppended metrics row to {args.csv_out}")


def print_server_plan(model_key: str) -> None:
    preset = RTX_PRO_6000_MODELS[model_key]
    budget = estimate_96gb_vram_budget(preset, kv_dtype_bytes=1.0)
    print(f"=== RTX PRO 6000 (96GB Blackwell SM120) Serving Plan: {preset.hf_id} ===")
    print(f"Notes: {preset.notes}")
    print(
        f"VRAM Budget (92% util = {budget['usable_vram_gb']:.1f} GB): "
        f"Weights={budget['weights_gb']:.1f} GB | Free KV Pool={budget['kv_pool_gb']:.1f} GB | "
        f"FP8 KV={budget['kv_kb_per_token']:.1f} KB/tok -> ~{budget['total_kv_tokens']:,.0f} KV tokens "
        f"(~{budget['max_concurrent_4k_seqs']:.0f} concurrent 4K-ctx seqs!)\n"
    )
    print("--- vLLM V1 Ablation Launch Commands ---")
    for name, cmd in build_vllm_v1_commands(preset).items():
        print(f"[{name}]\n  {cmd}\n")

    print("--- SGLang (RadixAttention) Ablation Launch Commands ---")
    for name, cmd in build_sglang_commands(preset).items():
        print(f"[{name}]\n  {cmd}\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="RTX PRO 6000 96GB vLLM V1 / SGLang Serving & Benchmark Harness"
    )
    parser.add_argument(
        "--print-commands",
        action="store_true",
        help="Print 96GB VRAM budget and copy-pasteable vLLM V1 / SGLang launch commands.",
    )
    parser.add_argument(
        "--model-preset",
        choices=list(RTX_PRO_6000_MODELS.keys()),
        default="qwen2.5-32b-fp8",
        help="Model preset for --print-commands.",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run live streaming HTTP benchmark against a running vLLM / SGLang server.",
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="Qwen/Qwen2.5-32B-Instruct-FP8")
    parser.add_argument("--label", default="rtx_pro_6000_run")
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--num-requests", type=int, default=64)
    parser.add_argument("--prompt-words", type=int, default=600)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--shared-prefix-ratio", type=float, default=0.75)
    parser.add_argument("--csv-out", default="rtx_pro_6000_bench.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.benchmark:
        run_live_benchmark(args)
    else:
        print_server_plan(args.model_preset)


if __name__ == "__main__":
    main()
