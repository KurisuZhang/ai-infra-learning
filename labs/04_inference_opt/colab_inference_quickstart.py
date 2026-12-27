"""Tier 2 Lab (Google Colab T4 16GB / L4 24GB): Inference Optimization Quickstart.

Designed to be either copy-pasted cell-by-cell (`# %%`) into a Google Colab GPU
notebook or executed directly via `python colab_inference_quickstart.py`.

Covers 4 hands-on GPU experiments sized for 16GB–24GB VRAM:
  Cell 1: GPU Hardware & Precision Capability Inspector (T4 Turing vs L4 Ada)
  Cell 2: Real KV-Cache Impact (`use_cache=True` vs `use_cache=False`) & 4-bit NF4 VRAM
  Cell 3: `torch.compile(mode="reduce-overhead")` CUDA Graph Decode Speedup
  Cell 4: Lightweight vLLM Offline Throughput & Prefix-Caching Benchmark on T4/L4

Run locally without GPU to inspect experiment plan:
    python colab_inference_quickstart.py --dry-run
"""

from __future__ import annotations

import argparse
import time
from typing import Dict, List


# %% [markdown]
# ### Cell 0 (Colab Setup — run once in a Colab cell)
# ```bash
# !pip install -q -U torch transformers accelerate bitsandbytes vllm
# ```


# %% Cell 1: Hardware & Precision Inspector
def inspect_gpu_capabilities() -> Dict[str, object]:
    """Detect GPU architecture (T4 sm_75 vs L4 sm_89 vs Blackwell sm_120) and dtypes."""
    import torch

    if not torch.cuda.is_available():
        return {"cuda_available": False, "device": "cpu"}

    props = torch.cuda.get_device_properties(0)
    cc = (props.major, props.minor)
    info = {
        "cuda_available": True,
        "name": props.name,
        "vram_gb": round(props.total_memory / (1024**3), 2),
        "compute_capability": f"sm_{props.major}{props.minor}",
        "bf16_native": cc >= (8, 0),
        "fp8_tensor_core": cc >= (8, 9),  # Ada L4 (8.9), Hopper H100 (9.0), Blackwell (10.0/12.0)
        "recommended_model": (
            "Qwen/Qwen2.5-7B-Instruct (4-bit NF4 / AWQ)"
            if props.total_memory < 20 * (1024**3)
            else "Qwen/Qwen2.5-7B-Instruct (BF16) or 14B-AWQ"
        ),
    }
    print("=== Cell 1: Colab GPU Capability Report ===")
    for k, v in info.items():
        print(f"  {k:<22}: {v}")
    return info


# %% Cell 2: HuggingFace KV-Cache Speedup (use_cache=True vs False) + 4-bit Quantization
def benchmark_hf_kv_cache_and_4bit(
    model_id: str = "Qwen/Qwen2.5-1.5B-Instruct",
    load_in_4bit: bool = False,
    output_lengths: List[int] = (32, 64, 128),
) -> None:
    """Measure O(T^2) vs O(T) decode scaling with `use_cache=False` vs `use_cache=True`."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    load_kwargs = {"device_map": "auto"}
    if load_in_4bit:
        from transformers import BitsAndBytesConfig

        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
    else:
        load_kwargs["torch_dtype"] = dtype

    print(f"\n=== Cell 2: Loading {model_id} (4bit={load_in_4bit}) ===")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs).eval()

    prompt = (
        "Explain why PagedAttention and Continuous Batching dramatically improve "
        "LLM serving throughput and tail latency on modern GPUs:"
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    vram_mb = torch.cuda.memory_allocated() / (1024**2)
    print(f"Model VRAM footprint: {vram_mb:.1f} MB")

    print(f"{'New Tokens':>10} | {'use_cache=False (ms)':>20} | {'use_cache=True (ms)':>19} | {'Speedup':>8}")
    print("-" * 68)
    for n_tok in output_lengths:
        times = {}
        for use_cache in (False, True):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                model.generate(
                    **inputs,
                    max_new_tokens=n_tok,
                    min_new_tokens=n_tok,
                    do_sample=False,
                    use_cache=use_cache,
                    pad_token_id=tokenizer.eos_token_id,
                )
            torch.cuda.synchronize()
            times[use_cache] = (time.perf_counter() - t0) * 1000.0
        speedup = times[False] / max(times[True], 1e-6)
        print(f"{n_tok:10d} | {times[False]:20.1f} | {times[True]:19.1f} | {speedup:7.2f}x")


# %% Cell 3: torch.compile (CUDA Graph reduce-overhead) Decode Microbenchmark
def benchmark_torch_compile_decode_step(
    d_model: int = 4096,
    d_ff: int = 11008,
    num_layers: int = 4,
    num_iters: int = 100,
) -> None:
    """Measure Python/kernel launch overhead reduction via `torch.compile(mode='reduce-overhead')`."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class TinyDecodeStack(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.LayerNorm(d_model),
                        nn.Linear(d_model, d_ff, bias=False),
                        nn.SiLU(),
                        nn.Linear(d_ff, d_model, bias=False),
                    )
                    for _ in range(num_layers)
                ]
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for layer in self.layers:
                x = x + layer(x)
            return x

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = TinyDecodeStack().to(device="cuda", dtype=dtype).eval()
    compiled = torch.compile(model, mode="reduce-overhead")
    x = torch.randn(1, 1, d_model, device="cuda", dtype=dtype)  # Batch=1 decode token!

    def _bench(fn) -> float:
        with torch.no_grad():
            for _ in range(10):  # Warmup & CUDA Graph capture
                fn(x)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(num_iters):
                fn(x)
            torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0 / num_iters

    eager_ms = _bench(model)
    comp_ms = _bench(compiled)
    print("\n=== Cell 3: torch.compile (CUDA Graph) Batch=1 Decode Speedup ===")
    print(f"  Eager decode step:              {eager_ms:.3f} ms/step")
    print(f"  Compiled (reduce-overhead):     {comp_ms:.3f} ms/step ({eager_ms / comp_ms:.2f}x speedup!)")


# %% Cell 4: Lightweight vLLM Offline Prefix-Caching & Batching Benchmark
def benchmark_vllm_offline_prefix_cache(
    model_id: str = "Qwen/Qwen2.5-1.5B-Instruct",
    num_prompts: int = 24,
) -> None:
    """Compare vLLM offline throughput with and without Automatic Prefix Caching (APC)."""
    from vllm import LLM, SamplingParams

    shared_sys = (
        "You are an AI infrastructure assistant. "
        + " ".join(f"rule_{i}" for i in range(400))
        + "\nUser query: "
    )
    prompts = [f"{shared_sys}Explain optimization technique #{i} concisely." for i in range(num_prompts)]
    sampling = SamplingParams(temperature=0.0, max_tokens=64)

    print(f"\n=== Cell 4: vLLM Prefix Caching Comparison ({model_id}) ===")
    for enable_apc in (False, True):
        llm = LLM(
            model=model_id,
            dtype="half",
            enable_prefix_caching=enable_apc,
            gpu_memory_utilization=0.80,
            max_model_len=2048,
        )
        t0 = time.perf_counter()
        outputs = llm.generate(prompts, sampling)
        dt = time.perf_counter() - t0
        out_toks = sum(len(o.outputs[0].token_ids) for o in outputs)
        print(
            f"  enable_prefix_caching={str(enable_apc):<5} | wall={dt:5.2f}s | "
            f"throughput={out_toks / dt:7.1f} out tok/s"
        )
        del llm


def print_dry_run_plan() -> None:
    print("=== Colab Tier-2 Inference Quickstart (Dry-Run Plan) ===")
    steps = [
        "1. inspect_gpu_capabilities()       -> Detect T4 (sm_75) vs L4 (sm_89) & native FP8/BF16",
        "2. benchmark_hf_kv_cache_and_4bit() -> Measure O(T^2) vs O(T) decode speedup + 4-bit NF4 VRAM",
        "3. benchmark_torch_compile_decode() -> Measure CUDA Graph reduce-overhead batch=1 speedup",
        "4. benchmark_vllm_offline_prefix()  -> Measure vLLM Automatic Prefix Caching throughput gain",
    ]
    for s in steps:
        print(" ", s)
    print("\nUpload to Google Colab with T4/L4 GPU and run without --dry-run!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Colab T4/L4 Inference Quickstart")
    parser.add_argument("--dry-run", action="store_true", help="Print plan without requiring CUDA GPU.")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--skip-vllm", action="store_true")
    args = parser.parse_args()

    if args.dry_run:
        print_dry_run_plan()
        return

    info = inspect_gpu_capabilities()
    if not info.get("cuda_available"):
        print("No CUDA GPU detected. Re-run in Google Colab (T4/L4) or pass --dry-run.")
        return

    benchmark_hf_kv_cache_and_4bit(model_id=args.model, load_in_4bit=args.load_in_4bit)
    benchmark_torch_compile_decode_step()
    if not args.skip_vllm:
        benchmark_vllm_offline_prefix_cache(model_id=args.model)


if __name__ == "__main__":
    main()
