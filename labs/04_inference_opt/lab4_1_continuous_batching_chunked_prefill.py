"""Lab 4.1: LLM Serving Scheduler — Static vs. Continuous Batching vs. Chunked Prefill.

Compares three production scheduling policies on identical mixed workloads using
a Roofline-grounded iteration latency model:
  1. Static Batching (head-of-line blocking + prompt/decode padding waste)
  2. Continuous (Iteration-level) Batching (Orca / vLLM V0 prefill-prioritizing)
  3. Continuous Batching + Chunked Prefill (Sarathi-Serve / vLLM V1 token budget)

Metrics measured:
  - TTFT (Time To First Token): P50 / P95 / P99
  - ITL (Inter-Token Latency — captures decode stalls!): P50 / P95 / P99
  - TPOT (Time Per Output Token): P50 / P99
  - Output Throughput (tok/s), Goodput (req/s within TTFT & ITL SLAs), Wasted Pad Tokens

Run standalone:
    python lab4_1_continuous_batching_chunked_prefill.py
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import math
import numpy as np


@dataclass(frozen=True)
class HardwareModelSpec:
    """Roofline parameters for an LLM + GPU deployment.

    Default models a Qwen2.5-32B-FP8 deployment on a single
    NVIDIA RTX PRO 6000 (96GB Blackwell, ~1.8 TB/s GDDR7, ~1000 TFLOPS FP8 dense).
    """

    name: str = "Qwen2.5-32B-FP8 @ RTX PRO 6000 96GB"
    num_params_b: float = 32.0
    weight_bytes_per_param: float = 1.0  # FP8 = 1 byte/param
    n_layers: int = 64
    n_kv_heads: int = 8  # GQA
    head_dim: int = 128
    d_model: int = 5120
    kv_bytes_per_elem: float = 1.0  # FP8 KV cache (or 2.0 for BF16)
    mem_bandwidth_tb_s: float = 1.792  # TB/s
    compute_tflops: float = 650.0  # Sustained effective FP8 TFLOPS (~65% MFU)
    step_overhead_ms: float = 0.8  # Python scheduler + kernel launch overhead

    @property
    def weight_bytes(self) -> float:
        return self.num_params_b * 1e9 * self.weight_bytes_per_param

    @property
    def kv_bytes_per_token(self) -> float:
        # 2 (K and V) * n_layers * n_kv_heads * head_dim * bytes_per_elem
        return 2.0 * self.n_layers * self.n_kv_heads * self.head_dim * self.kv_bytes_per_elem

    def estimate_step_latency_ms(
        self,
        chunk_tokens_and_past: List[Tuple[int, int]],
    ) -> Tuple[float, float]:
        """Roofline step latency (ms) and compute utilization for one forward iteration.

        Args:
            chunk_tokens_and_past: List of `(num_new_tokens, past_kv_len)` for each
                sequence participating in this iteration step.
                - A decode sequence contributes `(1, past_kv_len)`.
                - A prefill chunk contributes `(chunk_len, past_kv_len)`.

        Returns:
            `(step_latency_ms, ideal_compute_ms)` for time-weighted MFU tracking.
        """
        if not chunk_tokens_and_past:
            return 0.0, 0.0

        total_tokens = sum(c for c, _ in chunk_tokens_and_past)
        bw_bytes_per_ms = self.mem_bandwidth_tb_s * 1e12 / 1e3
        flops_per_ms = self.compute_tflops * 1e12 / 1e3

        # 1) Linear projections (QKV, O, FFN): shared weights read once per step
        proj_mem_ms = self.weight_bytes / bw_bytes_per_ms
        proj_flops = 2.0 * (self.num_params_b * 1e9) * total_tokens
        proj_compute_ms = proj_flops / flops_per_ms
        proj_ms = max(proj_mem_ms, proj_compute_ms)

        # 2) Attention phase: read past + new KV cache per active sequence
        kv_read_bytes = sum(
            (past + chunk) * self.kv_bytes_per_token
            for chunk, past in chunk_tokens_and_past
        )
        attn_mem_ms = kv_read_bytes / bw_bytes_per_ms
        # Causal attention FLOPs per token block: ~4 * L * d_model * chunk * (past + chunk / 2)
        attn_flops = sum(
            4.0 * self.n_layers * self.d_model * chunk * (past + 0.5 * chunk)
            for chunk, past in chunk_tokens_and_past
        )
        attn_compute_ms = attn_flops / flops_per_ms
        attn_ms = max(attn_mem_ms, attn_compute_ms)

        total_ms = self.step_overhead_ms + proj_ms + attn_ms
        ideal_compute_ms = proj_compute_ms + attn_compute_ms
        return total_ms, ideal_compute_ms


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

    def record_token_generated(self, now_ms: float) -> None:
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
        if len(self.token_times_ms) < 2:
            return []
        return [
            self.token_times_ms[i] - self.token_times_ms[i - 1]
            for i in range(1, len(self.token_times_ms))
        ]

    def tpot_ms(self) -> float:
        assert self.first_token_time_ms is not None and self.finish_time_ms is not None
        if self.req.output_len <= 1:
            return 0.0
        return (self.finish_time_ms - self.first_token_time_ms) / (self.req.output_len - 1)

    def e2e_latency_ms(self) -> float:
        assert self.finish_time_ms is not None
        return self.finish_time_ms - self.req.arrival_time_ms


@dataclass
class SimulationMetrics:
    policy: str
    num_requests: int
    total_output_tokens: int
    total_prompt_tokens: int
    makespan_s: float
    output_throughput_tok_s: float
    total_throughput_tok_s: float
    ttft_p50_ms: float
    ttft_p95_ms: float
    ttft_p99_ms: float
    itl_p50_ms: float
    itl_p95_ms: float
    itl_p99_ms: float
    tpot_p50_ms: float
    tpot_p99_ms: float
    e2e_mean_ms: float
    goodput_req_s: float
    sla_attainment_pct: float
    wasted_pad_tokens: int
    mean_compute_util: float
    num_steps: int


def generate_mixed_workload(
    num_requests: int = 40,
    arrival_rate_qps: float = 3.5,
    long_prompt_ratio: float = 0.25,
    seed: int = 42,
) -> List[InferenceRequest]:
    """Generate a realistic mixed workload of interactive chat + long-context RAG requests.

    Long prompts interleaved with ongoing decodes expose both:
      - Static batching's padding waste and head-of-line blocking
      - Unchunked continuous batching's decode generation stalls (P99 ITL spikes)
    """
    rng = np.random.default_rng(seed)
    inter_arrivals_ms = rng.exponential(scale=1000.0 / arrival_rate_qps, size=num_requests)
    arrivals_ms = np.cumsum(inter_arrivals_ms)
    arrivals_ms -= arrivals_ms[0]  # Start at t = 0

    requests: List[InferenceRequest] = []
    for idx in range(num_requests):
        if rng.random() < long_prompt_ratio:
            # Long RAG / code-context prompt with moderate response
            prompt_len = int(rng.integers(2048, 4097))
            output_len = int(rng.integers(24, 80))
        else:
            # Interactive chat request with diverse output lengths
            prompt_len = int(rng.integers(128, 513))
            output_len = int(rng.integers(32, 192))
        requests.append(
            InferenceRequest(
                req_id=idx,
                arrival_time_ms=float(arrivals_ms[idx]),
                prompt_len=prompt_len,
                output_len=output_len,
            )
        )
    return requests


def _aggregate_metrics(
    policy: str,
    completed: List[RequestRuntime],
    start_ms: float,
    end_ms: float,
    wasted_pad_tokens: int,
    step_timings: List[Tuple[float, float]],
    ttft_sla_ms: float,
    itl_p99_sla_ms: float,
) -> SimulationMetrics:
    assert completed, "No completed requests to aggregate."
    ttfts = np.array([r.ttft_ms() for r in completed], dtype=np.float64)
    tpots = np.array([r.tpot_ms() for r in completed], dtype=np.float64)
    e2es = np.array([r.e2e_latency_ms() for r in completed], dtype=np.float64)

    all_itls: List[float] = []
    for r in completed:
        all_itls.extend(r.itls_ms())
    itls = np.array(all_itls if all_itls else [0.0], dtype=np.float64)

    makespan_s = max((end_ms - start_ms) / 1000.0, 1e-9)
    total_output_tokens = sum(r.req.output_len for r in completed)
    total_prompt_tokens = sum(r.req.prompt_len for r in completed)

    # Goodput: request meets TTFT SLA AND its worst/P99 per-token ITL meets SLA
    good_reqs = 0
    for r in completed:
        req_itls = r.itls_ms()
        req_itl_p99 = float(np.percentile(req_itls, 99)) if req_itls else 0.0
        if r.ttft_ms() <= ttft_sla_ms and req_itl_p99 <= itl_p99_sla_ms:
            good_reqs += 1

    total_busy_ms = sum(t for t, _ in step_timings)
    total_compute_ms = sum(c for _, c in step_timings)
    time_weighted_util = min(1.0, total_compute_ms / max(total_busy_ms, 1e-9))

    return SimulationMetrics(
        policy=policy,
        num_requests=len(completed),
        total_output_tokens=total_output_tokens,
        total_prompt_tokens=total_prompt_tokens,
        makespan_s=makespan_s,
        output_throughput_tok_s=total_output_tokens / makespan_s,
        total_throughput_tok_s=(total_output_tokens + total_prompt_tokens) / makespan_s,
        ttft_p50_ms=float(np.percentile(ttfts, 50)),
        ttft_p95_ms=float(np.percentile(ttfts, 95)),
        ttft_p99_ms=float(np.percentile(ttfts, 99)),
        itl_p50_ms=float(np.percentile(itls, 50)),
        itl_p95_ms=float(np.percentile(itls, 95)),
        itl_p99_ms=float(np.percentile(itls, 99)),
        tpot_p50_ms=float(np.percentile(tpots, 50)),
        tpot_p99_ms=float(np.percentile(tpots, 99)),
        e2e_mean_ms=float(np.mean(e2es)),
        goodput_req_s=good_reqs / makespan_s,
        sla_attainment_pct=100.0 * good_reqs / len(completed),
        wasted_pad_tokens=wasted_pad_tokens,
        mean_compute_util=time_weighted_util,
        num_steps=len(step_timings),
    )


def simulate_static_batching(
    requests: List[InferenceRequest],
    hw: HardwareModelSpec = HardwareModelSpec(),
    max_batch_size: int = 8,
    batch_wait_window_ms: float = 50.0,
    ttft_sla_ms: float = 2000.0,
    itl_p99_sla_ms: float = 100.0,
) -> SimulationMetrics:
    """Policy 1: Classic Static Batching.

    Waits briefly (or until `max_batch_size` requests accumulate), pads all prompts
    in the batch to `max_prompt_len`, runs prefill together, then decodes until the
    longest `output_len` in the batch finishes. Finished requests sit idle generating
    wasted pad tokens while new arrivals suffer head-of-line blocking.
    """
    pending = sorted(requests, key=lambda r: r.arrival_time_ms)
    idx = 0
    now_ms = 0.0
    start_ms = pending[0].arrival_time_ms if pending else 0.0
    completed: List[RequestRuntime] = []
    wasted_pad_tokens = 0
    step_timings: List[Tuple[float, float]] = []

    while idx < len(pending):
        # Advance clock to next arrival if queue is empty
        if pending[idx].arrival_time_ms > now_ms:
            now_ms = pending[idx].arrival_time_ms

        # Optional batch formation window when queue is smaller than max_batch_size
        window_end = now_ms + batch_wait_window_ms
        batch_reqs: List[RequestRuntime] = []
        while idx < len(pending) and len(batch_reqs) < max_batch_size:
            if pending[idx].arrival_time_ms <= now_ms:
                batch_reqs.append(RequestRuntime(pending[idx]))
                idx += 1
            elif len(batch_reqs) < max_batch_size and pending[idx].arrival_time_ms <= window_end:
                now_ms = pending[idx].arrival_time_ms
                batch_reqs.append(RequestRuntime(pending[idx]))
                idx += 1
            else:
                break

        # 1) Padded Prefill Step: all sequences padded to max prompt length in batch
        max_prompt = max(r.req.prompt_len for r in batch_reqs)
        wasted_pad_tokens += sum(max_prompt - r.req.prompt_len for r in batch_reqs)
        prefill_spec = [(max_prompt, 0) for _ in batch_reqs]
        step_ms, compute_ms = hw.estimate_step_latency_ms(prefill_spec)
        now_ms += step_ms
        useful_frac = sum(r.req.prompt_len for r in batch_reqs) / max(max_prompt * len(batch_reqs), 1)
        step_timings.append((step_ms, compute_ms * useful_frac))
        for r in batch_reqs:
            r.prefill_done = r.req.prompt_len
            r.record_token_generated(now_ms)

        # 2) Padded Decode Steps: run until the longest request in batch completes
        max_output = max(r.req.output_len for r in batch_reqs)
        for decode_step in range(1, max_output):
            past_len = max_prompt + decode_step
            decode_spec = [(1, past_len) for _ in batch_reqs]
            step_ms, compute_ms = hw.estimate_step_latency_ms(decode_spec)
            now_ms += step_ms
            active_in_batch = sum(1 for r in batch_reqs if not r.is_finished)
            step_timings.append((step_ms, compute_ms * (active_in_batch / len(batch_reqs))))
            for r in batch_reqs:
                if not r.is_finished:
                    r.record_token_generated(now_ms)
                else:
                    # Slot already finished, forced to compute wasted pad token
                    wasted_pad_tokens += 1

        completed.extend(batch_reqs)

    return _aggregate_metrics(
        policy=f"Static Batching (B={max_batch_size})",
        completed=completed,
        start_ms=start_ms,
        end_ms=now_ms,
        wasted_pad_tokens=wasted_pad_tokens,
        step_timings=step_timings,
        ttft_sla_ms=ttft_sla_ms,
        itl_p99_sla_ms=itl_p99_sla_ms,
    )


def simulate_continuous_batching(
    requests: List[InferenceRequest],
    hw: HardwareModelSpec = HardwareModelSpec(),
    max_batch_size: int = 16,
    ttft_sla_ms: float = 2000.0,
    itl_p99_sla_ms: float = 100.0,
) -> SimulationMetrics:
    """Policy 2: Continuous (Iteration-level) Batching without Chunked Prefill (vLLM V0 style).

    Finished requests exit immediately (zero decode padding waste) and waiting requests
    enter immediately when batch slots open. However, prefill steps run full prompts
    un-chunked with prefill priority — causing severe generation stalls (ITL spikes)
    for currently decoding requests whenever a long prompt arrives!
    """
    pending = sorted(requests, key=lambda r: r.arrival_time_ms)
    next_idx = 0
    waiting: List[RequestRuntime] = []
    running_decode: List[RequestRuntime] = []
    completed: List[RequestRuntime] = []
    step_timings: List[Tuple[float, float]] = []

    now_ms = pending[0].arrival_time_ms if pending else 0.0
    start_ms = now_ms

    while next_idx < len(pending) or waiting or running_decode:
        # Enqueue arrived requests
        while next_idx < len(pending) and pending[next_idx].arrival_time_ms <= now_ms:
            waiting.append(RequestRuntime(pending[next_idx]))
            next_idx += 1

        if not waiting and not running_decode:
            now_ms = pending[next_idx].arrival_time_ms
            continue

        # Prefill-prioritizing admission (classic vLLM V0): run full prefills for
        # available slots before resuming decode steps.
        free_slots = max_batch_size - len(running_decode)
        prefill_batch: List[RequestRuntime] = []
        if waiting and free_slots > 0:
            admit_count = min(len(waiting), free_slots)
            prefill_batch = waiting[:admit_count]
            waiting = waiting[admit_count:]

        if prefill_batch:
            step_spec = [(r.req.prompt_len, 0) for r in prefill_batch]
            step_ms, compute_ms = hw.estimate_step_latency_ms(step_spec)
            now_ms += step_ms
            step_timings.append((step_ms, compute_ms))
            for r in prefill_batch:
                r.prefill_done = r.req.prompt_len
                r.record_token_generated(now_ms)
                if r.is_finished:
                    completed.append(r)
                else:
                    running_decode.append(r)
        else:
            # Pure decode iteration across all active decoding sequences
            step_spec = [
                (1, r.req.prompt_len + r.decode_done) for r in running_decode
            ]
            step_ms, compute_ms = hw.estimate_step_latency_ms(step_spec)
            now_ms += step_ms
            step_timings.append((step_ms, compute_ms))
            still_running: List[RequestRuntime] = []
            for r in running_decode:
                r.record_token_generated(now_ms)
                if r.is_finished:
                    completed.append(r)
                else:
                    still_running.append(r)
            running_decode = still_running

    return _aggregate_metrics(
        policy=f"Continuous Batching (vLLM V0, B={max_batch_size})",
        completed=completed,
        start_ms=start_ms,
        end_ms=now_ms,
        wasted_pad_tokens=0,
        step_timings=step_timings,
        ttft_sla_ms=ttft_sla_ms,
        itl_p99_sla_ms=itl_p99_sla_ms,
    )


def simulate_chunked_prefill(
    requests: List[InferenceRequest],
    hw: HardwareModelSpec = HardwareModelSpec(),
    max_batch_size: int = 16,
    token_budget: int = 512,
    ttft_sla_ms: float = 2000.0,
    itl_p99_sla_ms: float = 100.0,
) -> SimulationMetrics:
    """Policy 3: Continuous Batching + Chunked Prefill (Sarathi-Serve / vLLM V1 style).

    Every iteration executes a unified mixed batch capped at `token_budget` tokens:
      1. Decode-first reservation: every active decode sequence gets 1 token first
         (guarantees zero starvation and bounded ITL!).
      2. Prefill piggybacking: remaining token budget is filled by chunking one or
         more prefilling requests, amortizing model weight reads across both decode
         and prefill (Sarathi-Serve "stall-free batching").
    """
    assert token_budget >= max_batch_size, (
        "token_budget must be >= max_batch_size so all active decodes fit in one step."
    )
    pending = sorted(requests, key=lambda r: r.arrival_time_ms)
    next_idx = 0
    waiting: List[RequestRuntime] = []
    running_prefill: List[RequestRuntime] = []
    running_decode: List[RequestRuntime] = []
    completed: List[RequestRuntime] = []
    step_timings: List[Tuple[float, float]] = []

    now_ms = pending[0].arrival_time_ms if pending else 0.0
    start_ms = now_ms

    while next_idx < len(pending) or waiting or running_prefill or running_decode:
        while next_idx < len(pending) and pending[next_idx].arrival_time_ms <= now_ms:
            waiting.append(RequestRuntime(pending[next_idx]))
            next_idx += 1

        if not waiting and not running_prefill and not running_decode:
            now_ms = pending[next_idx].arrival_time_ms
            continue

        # Admit waiting requests into active prefill pool up to max_batch_size
        active_count = len(running_decode) + len(running_prefill)
        while waiting and active_count < max_batch_size:
            running_prefill.append(waiting.pop(0))
            active_count += 1

        # 1) Schedule ALL active decode requests first (1 token each)
        step_spec: List[Tuple[int, int]] = []
        scheduled_decodes = list(running_decode)
        for r in scheduled_decodes:
            step_spec.append((1, r.req.prompt_len + r.decode_done))

        budget_left = token_budget - len(scheduled_decodes)

        # 2) Fill remaining token budget with chunks of prefilling requests (FCFS)
        scheduled_prefills: List[Tuple[RequestRuntime, int]] = []
        for r in running_prefill:
            if budget_left <= 0:
                break
            chunk = min(r.remaining_prefill, budget_left)
            if chunk > 0:
                step_spec.append((chunk, r.prefill_done))
                scheduled_prefills.append((r, chunk))
                budget_left -= chunk

        # Execute unified hybrid iteration
        step_ms, compute_ms = hw.estimate_step_latency_ms(step_spec)
        now_ms += step_ms
        step_timings.append((step_ms, compute_ms))

        # Update decode sequences
        next_decodes: List[RequestRuntime] = []
        for r in scheduled_decodes:
            r.record_token_generated(now_ms)
            if r.is_finished:
                completed.append(r)
            else:
                next_decodes.append(r)

        # Update chunked prefill sequences
        completed_prefill_ids = set()
        for r, chunk in scheduled_prefills:
            r.prefill_done += chunk
            if r.is_prefill_complete:
                completed_prefill_ids.add(r.req.req_id)
                r.record_token_generated(now_ms)
                if r.is_finished:
                    completed.append(r)
                else:
                    next_decodes.append(r)

        running_prefill = [
            r for r in running_prefill if r.req.req_id not in completed_prefill_ids
        ]
        running_decode = next_decodes

    return _aggregate_metrics(
        policy=f"Chunked Prefill (vLLM V1, budget={token_budget})",
        completed=completed,
        start_ms=start_ms,
        end_ms=now_ms,
        wasted_pad_tokens=0,
        step_timings=step_timings,
        ttft_sla_ms=ttft_sla_ms,
        itl_p99_sla_ms=itl_p99_sla_ms,
    )


def sweep_chunked_prefill_budgets(
    requests: List[InferenceRequest],
    budgets: List[int],
    hw: HardwareModelSpec = HardwareModelSpec(),
    max_batch_size: int = 16,
    ttft_sla_ms: float = 2000.0,
    itl_p99_sla_ms: float = 100.0,
) -> List[Tuple[int, SimulationMetrics]]:
    """Sweep `token_budget` to chart the TTFT vs. P99-ITL Pareto frontier."""
    results: List[Tuple[int, SimulationMetrics]] = []
    for budget in budgets:
        m = simulate_chunked_prefill(
            requests=requests,
            hw=hw,
            max_batch_size=max_batch_size,
            token_budget=budget,
            ttft_sla_ms=ttft_sla_ms,
            itl_p99_sla_ms=itl_p99_sla_ms,
        )
        results.append((budget, m))
    return results


def format_metrics_table(results: List[SimulationMetrics]) -> str:
    header = (
        f"{'Policy':<44} | {'TTFT P50/P99 (ms)':>19} | {'ITL P50/P99 (ms)':>18} | "
        f"{'Out tok/s':>9} | {'Goodput':>9} | {'PadTok':>7} | {'MFU':>5}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for m in results:
        ttft_str = f"{m.ttft_p50_ms:7.1f} / {m.ttft_p99_ms:7.1f}"
        itl_str = f"{m.itl_p50_ms:6.1f} / {m.itl_p99_ms:7.1f}"
        lines.append(
            f"{m.policy:<44} | {ttft_str:>19} | {itl_str:>18} | "
            f"{m.output_throughput_tok_s:9.1f} | {m.goodput_req_s:5.2f} r/s | "
            f"{m.wasted_pad_tokens:7d} | {100.0 * m.mean_compute_util:4.1f}%"
        )
    return "\n".join(lines)


def main() -> None:
    hw = HardwareModelSpec()
    workload = generate_mixed_workload(
        num_requests=48,
        arrival_rate_qps=3.2,
        long_prompt_ratio=0.25,
        seed=42,
    )
    ttft_sla = 2500.0
    itl_sla = 100.0

    print(f"=== Lab 4.1: Serving Scheduler Comparison ({hw.name}) ===")
    print(
        f"Workload: {len(workload)} requests (25% long RAG 2k-4k prompts, 75% chat 128-512), "
        f"SLA: TTFT <= {ttft_sla:.0f} ms, P99 ITL <= {itl_sla:.0f} ms\n"
    )

    m_static = simulate_static_batching(
        workload, hw=hw, max_batch_size=8, ttft_sla_ms=ttft_sla, itl_p99_sla_ms=itl_sla
    )
    m_cont = simulate_continuous_batching(
        workload, hw=hw, max_batch_size=16, ttft_sla_ms=ttft_sla, itl_p99_sla_ms=itl_sla
    )
    m_chunk = simulate_chunked_prefill(
        workload,
        hw=hw,
        max_batch_size=16,
        token_budget=512,
        ttft_sla_ms=ttft_sla,
        itl_p99_sla_ms=itl_sla,
    )

    print(format_metrics_table([m_static, m_cont, m_chunk]))

    itl_reduction = m_cont.itl_p99_ms / max(m_chunk.itl_p99_ms, 1e-6)
    print(
        f"\nKey Insight: Chunked Prefill (budget=512) cuts P99 ITL decode stall by "
        f"{itl_reduction:.2f}x ({m_cont.itl_p99_ms:.1f} ms -> {m_chunk.itl_p99_ms:.1f} ms) "
        f"and eliminates {m_static.wasted_pad_tokens:,} wasted padding tokens vs Static Batching."
    )

    print("\n=== Token Budget Sweep (Sarathi-Serve / vLLM V1 Pareto Frontier) ===")
    sweep = sweep_chunked_prefill_budgets(
        workload,
        budgets=[128, 256, 512, 1024, 2048],
        hw=hw,
        max_batch_size=16,
        ttft_sla_ms=ttft_sla,
        itl_p99_sla_ms=itl_sla,
    )
    print(format_metrics_table([m for _, m in sweep]))


if __name__ == "__main__":
    main()
