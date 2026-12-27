"""Comprehensive Pytest Suite for Module 4 (Inference Optimization Track).

Verifies all 5 Tier-1 Python labs (numerical accuracy, algorithmic invariants,
statistical goodness-of-fit, SLA/latency improvements) plus AST syntax and helper
logic of the Tier-2 Colab and Tier-3 RTX PRO 6000 GPU benchmark scripts.

Run with:
    /Users/lin/Desktop/ai-infra/labs/.venv/bin/pytest /Users/lin/Desktop/ai-infra/labs/04_inference_opt/ -v
"""

from __future__ import annotations

import ast
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

import lab4_1_continuous_batching_chunked_prefill as lab4_1
import lab4_2_paged_attention_radix_cache as lab4_2
import lab4_3_quantization_fp8_w4a16_awq as lab4_3
import lab4_4_speculative_decoding_mtp as lab4_4
import lab4_5_pd_disagg_and_moe_serving as lab4_5
import rtx_pro_6000_vllm_sglang_bench as rtx_bench


# =============================================================================
# Lab 4.1: Continuous Batching & Chunked Prefill Scheduler Tests
# =============================================================================


class TestLab41Schedulers:
    def test_all_policies_complete_requests_and_conserve_tokens(self):
        hw = lab4_1.HardwareModelSpec()
        wl = lab4_1.generate_mixed_workload(num_requests=32, arrival_rate_qps=3.2, seed=42)
        expected_out = sum(r.output_len for r in wl)
        expected_in = sum(r.prompt_len for r in wl)

        m_static = lab4_1.simulate_static_batching(wl, hw=hw, max_batch_size=8)
        m_cont = lab4_1.simulate_continuous_batching(wl, hw=hw, max_batch_size=16)
        m_chunk = lab4_1.simulate_chunked_prefill(wl, hw=hw, max_batch_size=16, token_budget=512)

        for m in (m_static, m_cont, m_chunk):
            assert m.num_requests == len(wl)
            assert m.total_output_tokens == expected_out
            assert m.total_prompt_tokens == expected_in
            assert m.output_throughput_tok_s > 0
            assert m.ttft_p50_ms > 0
            assert m.ttft_p99_ms >= m.ttft_p50_ms
            assert m.itl_p99_ms >= m.itl_p50_ms

        # Static batching wastes significant pad tokens; continuous/chunked waste zero
        assert m_static.wasted_pad_tokens > 0
        assert m_cont.wasted_pad_tokens == 0
        assert m_chunk.wasted_pad_tokens == 0

    def test_continuous_beats_static_and_chunked_slashes_p99_itl_stall(self):
        hw = lab4_1.HardwareModelSpec()
        wl = lab4_1.generate_mixed_workload(
            num_requests=48, arrival_rate_qps=3.2, long_prompt_ratio=0.25, seed=42
        )
        m_static = lab4_1.simulate_static_batching(
            wl, hw=hw, max_batch_size=8, ttft_sla_ms=2500.0, itl_p99_sla_ms=100.0
        )
        m_cont = lab4_1.simulate_continuous_batching(
            wl, hw=hw, max_batch_size=16, ttft_sla_ms=2500.0, itl_p99_sla_ms=100.0
        )
        m_chunk = lab4_1.simulate_chunked_prefill(
            wl,
            hw=hw,
            max_batch_size=16,
            token_budget=512,
            ttft_sla_ms=2500.0,
            itl_p99_sla_ms=100.0,
        )

        # Continuous batching beats static batching on output throughput & mean E2E latency
        assert m_cont.output_throughput_tok_s > m_static.output_throughput_tok_s
        assert m_cont.e2e_mean_ms < m_static.e2e_mean_ms

        # Chunked prefill drastically reduces P99 ITL decode stalls vs unchunked continuous batching!
        assert m_chunk.itl_p99_ms < m_cont.itl_p99_ms * 0.5
        # And achieves strictly better SLA Goodput under strict ITL SLA
        assert m_chunk.goodput_req_s > m_cont.goodput_req_s

    def test_token_budget_sweep_tradeoff(self):
        hw = lab4_1.HardwareModelSpec()
        wl = lab4_1.generate_mixed_workload(num_requests=24, arrival_rate_qps=3.0, seed=7)
        sweep = lab4_1.sweep_chunked_prefill_budgets(wl, budgets=[128, 512, 2048], hw=hw)
        assert len(sweep) == 3
        by_budget = dict(sweep)
        # Tighter token budget yields strictly lower P99 ITL decode latency than huge budget
        assert by_budget[128].itl_p99_ms < by_budget[2048].itl_p99_ms


# =============================================================================
# Lab 4.2: PagedAttention & RadixAttention Prefix Cache Tests
# =============================================================================


class TestLab42PagedAndRadix:
    @pytest.mark.parametrize(
        "n_q_heads,n_kv_heads,block_size",
        [(4, 4, 4), (8, 2, 4), (8, 1, 8)],  # MHA, 4:1 GQA, MQA
    )
    def test_paged_attention_matches_dense_numerically(self, n_q_heads, n_kv_heads, block_size):
        torch.manual_seed(123)
        head_dim = 32
        mgr = lab4_2.PagedKVCacheManager(
            num_blocks=64, block_size=block_size, n_kv_heads=n_kv_heads, head_dim=head_dim
        )

        # Allocate interleaved chunks across 3 variable-length sequences to guarantee
        # non-contiguous physical blocks & partial tail blocks!
        seq_lens = [1, block_size * 2 + 3, block_size * 4]
        k_seqs = [torch.randn(L, n_kv_heads, head_dim) for L in seq_lens]
        v_seqs = [torch.randn(L, n_kv_heads, head_dim) for L in seq_lens]

        for sid in range(3):
            mgr.create_sequence(sid)
        # Interleave writes token-by-token / chunk-by-chunk so physical blocks scatter
        cursors = [0, 0, 0]
        while any(cursors[i] < seq_lens[i] for i in range(3)):
            for sid in range(3):
                rem = seq_lens[sid] - cursors[sid]
                if rem > 0:
                    step = min(3, rem)
                    s, e = cursors[sid], cursors[sid] + step
                    mgr.append_tokens(sid, k_seqs[sid][s:e], v_seqs[sid][s:e])
                    cursors[sid] = e

        q = torch.randn(3, n_q_heads, head_dim)
        bt, lens = mgr.get_padded_block_tables([0, 1, 2])
        out_paged = lab4_2.paged_attention_forward(q, mgr.k_cache, mgr.v_cache, bt, lens)
        out_dense = lab4_2.dense_attention_reference(q, k_seqs, v_seqs)

        max_err = (out_paged - out_dense).abs().max().item()
        assert max_err < 1e-5, f"PagedAttention diverged from dense ref: {max_err}"

    def test_copy_on_write_fork_preserves_isolation_and_accuracy(self):
        torch.manual_seed(7)
        mgr = lab4_2.PagedKVCacheManager(
            num_blocks=32, block_size=4, n_kv_heads=2, head_dim=16
        )
        k_shared = torch.randn(6, 2, 16)  # 1 full block + 2 tokens in partial tail block
        v_shared = torch.randn(6, 2, 16)
        mgr.create_sequence(0)
        mgr.append_tokens(0, k_shared, v_shared)
        used_before = mgr.allocator.num_used_blocks
        assert used_before == 2

        # Zero-copy fork -> no new blocks allocated, refcounts become 2
        mgr.fork_sequence(0, 1)
        assert mgr.allocator.num_used_blocks == used_before
        assert mgr.cow_copies_triggered == 0
        for bid in mgr.tables[0].physical_blocks:
            assert mgr.allocator.ref_counts[bid] == 2

        # Append to seq 1 into shared partial tail block -> triggers CoW copy!
        k_branch1 = torch.randn(3, 2, 16)
        v_branch1 = torch.randn(3, 2, 16)
        mgr.append_tokens(1, k_branch1, v_branch1)
        assert mgr.cow_copies_triggered == 1
        # Shared full block 0 still shared; tail block diverged!
        assert mgr.tables[0].physical_blocks[0] == mgr.tables[1].physical_blocks[0]
        assert mgr.tables[0].physical_blocks[1] != mgr.tables[1].physical_blocks[1]

        # Append different tokens to seq 0
        k_branch0 = torch.randn(2, 2, 16)
        v_branch0 = torch.randn(2, 2, 16)
        mgr.append_tokens(0, k_branch0, v_branch0)

        # Verify BOTH sequences match exact dense attention independently
        q = torch.randn(2, 4, 16)
        bt, lens = mgr.get_padded_block_tables([0, 1])
        out_paged = lab4_2.paged_attention_forward(q, mgr.k_cache, mgr.v_cache, bt, lens)
        out_dense = lab4_2.dense_attention_reference(
            q,
            [torch.cat([k_shared, k_branch0], 0), torch.cat([k_shared, k_branch1], 0)],
            [torch.cat([v_shared, v_branch0], 0), torch.cat([v_shared, v_branch1], 0)],
        )
        assert (out_paged - out_dense).abs().max().item() < 1e-5

        # Freeing both sequences returns ALL blocks back to free list
        mgr.free_sequence(0)
        mgr.free_sequence(1)
        assert mgr.allocator.num_used_blocks == 0

    def test_radix_tree_prefix_split_lock_and_lru_eviction(self):
        alloc = lab4_2.BlockAllocator(num_blocks=20)
        radix = lab4_2.RadixPrefixCache(alloc, block_size=2)

        # Insert seq A: [1,2, 3,4, 5,6] (3 blocks)
        b_a = [alloc.allocate() for _ in range(3)]
        radix.insert([1, 2, 3, 4, 5, 6], b_a)
        for bid in b_a:
            alloc.release(bid)  # Cache now solely owns b_a (refcount == 1)

        # Match partial prefix [1,2, 3,4, 9,10] -> should split edge at token 4!
        m = radix.match_prefix([1, 2, 3, 4, 9, 10])
        assert m.matched_tokens == 4
        assert m.matched_block_ids == b_a[:2]

        # Insert seq B sharing [1,2, 3,4] + new suffix [9,10] (1 new block)
        b_b_suffix = alloc.allocate()
        node_b = radix.insert([1, 2, 3, 4, 9, 10], b_a[:2] + [b_b_suffix])
        alloc.release(b_b_suffix)

        # Now tree has: root -> [1,2,3,4] -> ([5,6] older leaf, [9,10] newer leaf)
        assert radix.total_cached_blocks() == 4
        assert alloc.num_used_blocks == 4

        # Lock node_b ([1,2,3,4,9,10]) and evict 3 blocks:
        # Only unlocked older leaf [5,6] (1 block) may be evicted; locked path MUST survive!
        radix.lock_node(node_b)
        evicted = radix.evict(num_blocks_needed=3)
        assert evicted == 1
        assert radix.match_prefix([1, 2, 3, 4, 5, 6]).matched_tokens == 4  # [5,6] evicted
        assert radix.match_prefix([1, 2, 3, 4, 9, 10]).matched_tokens == 6  # [9,10] intact!

        # Unlock node_b and evict remaining 3 blocks -> cascades from leaf to parent!
        radix.unlock_node(node_b)
        evicted_rest = radix.evict(num_blocks_needed=3)
        assert evicted_rest == 3
        assert radix.total_cached_blocks() == 0
        assert alloc.num_used_blocks == 0


# =============================================================================
# Lab 4.3: Quantization (SmoothQuant W8A8, AWQ W4A16, Block FP8 E4M3FN) Tests
# =============================================================================


class TestLab43Quantization:
    def test_smoothquant_dramatically_reduces_outlier_w8a8_error(self):
        x_cal, x_test, w = lab4_3.generate_outlier_linear_problem(
            batch_tokens=128,
            in_features=512,
            out_features=512,
            outlier_fraction=0.02,
            outlier_scale=40.0,
            seed=42,
        )
        y_ref = x_test @ w.t()
        y_naive = lab4_3.linear_w8a8_naive(x_test, w)
        scales = lab4_3.compute_smoothquant_scales(x_cal, w, alpha=0.5)
        y_sq = lab4_3.linear_w8a8_smoothquant(x_test, w, scales)

        res_naive = lab4_3.evaluate_quantization("naive", y_ref, y_naive, 8.0)
        res_sq = lab4_3.evaluate_quantization("smoothquant", y_ref, y_sq, 8.0)

        # SmoothQuant should reduce MSE by >10x (>10 dB SQNR gain!)
        assert res_sq.mse < res_naive.mse * 0.1
        assert res_sq.sqnr_db > res_naive.sqnr_db + 10.0
        assert res_sq.cosine_sim > 0.999

    def test_awq_improves_w4a16_over_rtn_on_heldout_activations(self):
        x_cal, x_test, w = lab4_3.generate_outlier_linear_problem(
            batch_tokens=128,
            in_features=512,
            out_features=512,
            outlier_fraction=0.02,
            outlier_scale=40.0,
            seed=99,
        )
        y_ref = x_test @ w.t()
        y_rtn = lab4_3.linear_w4a16_rtn(x_test, w, group_size=128)
        awq_scales, best_alpha = lab4_3.search_awq_scales(x_cal, w, group_size=128)
        y_awq = lab4_3.linear_w4a16_awq(x_test, w, awq_scales, group_size=128)

        res_rtn = lab4_3.evaluate_quantization("rtn", y_ref, y_rtn, 4.156)
        res_awq = lab4_3.evaluate_quantization("awq", y_ref, y_awq, 4.156)

        assert best_alpha > 0.0
        assert res_awq.mse < res_rtn.mse * 0.7
        assert res_awq.sqnr_db > res_rtn.sqnr_db + 1.5

    def test_fp8_e4m3fn_format_and_deepseek_blockwise_scaling(self):
        # Verify E4M3FN numerical range, exact representable powers of 2, clamping at 448, and sign symmetry
        vals = torch.tensor([-1000.0, -448.0, -1.5, 0.0, 2.0**-9, 1.5, 448.0, 1000.0])
        q = lab4_3.simulate_fp8_e4m3fn(vals)
        expected = torch.tensor([-448.0, -448.0, -1.5, 0.0, 2.0**-9, 1.5, 448.0, 448.0])
        assert torch.allclose(q, expected, atol=1e-7)

        # Verify DeepSeek-V3 block-wise FP8 beats per-tensor FP8 under activation outliers
        _, x_test, w = lab4_3.generate_outlier_linear_problem(
            batch_tokens=128,
            in_features=512,
            out_features=512,
            outlier_fraction=0.02,
            outlier_scale=40.0,
            seed=7,
        )
        y_ref = x_test @ w.t()
        y_tensor = lab4_3.linear_fp8_per_tensor(x_test, w)
        y_block = lab4_3.linear_fp8_deepseek_blockwise(x_test, w, block_size=128)

        res_tensor = lab4_3.evaluate_quantization("fp8_tensor", y_ref, y_tensor, 8.0)
        res_block = lab4_3.evaluate_quantization("fp8_deepseek", y_ref, y_block, 8.002)

        assert res_block.mse < res_tensor.mse
        assert res_block.sqnr_db > res_tensor.sqnr_db + 2.0
        assert res_block.sqnr_db > 30.0


# =============================================================================
# Lab 4.4: Lossless Speculative Decoding & MTP Tests
# =============================================================================


class TestLab44SpeculativeDecoding:
    def test_exact_statistical_distribution_equivalence(self):
        # Deliberately mismatched draft (alpha ~= 0.55) must STILL produce exact target distribution!
        rep1, rep2 = lab4_4.run_statistical_equivalence_test(
            vocab_size=10, num_trials=12000, lookahead_k=3, seed=123
        )
        # Single-token marginal goodness-of-fit
        assert 0.35 < rep1.empirical_acceptance < 0.75
        assert rep1.tvd < 0.025
        assert rep1.p_value > 0.01, f"1-step chi2 rejected exactness: p={rep1.p_value}"

        # Multi-token joint sequence distribution goodness-of-fit
        assert rep2.tvd < 0.035
        assert rep2.p_value > 0.01, f"2-step joint chi2 rejected exactness: p={rep2.p_value}"

    def test_speedup_and_tokens_per_verify_match_theory(self):
        k = 4
        t_low, d_low, a_low = lab4_4.build_aligned_markov_pair(vocab_size=16, target_alpha=0.40, seed=11)
        t_high, d_high, a_high = lab4_4.build_aligned_markov_pair(vocab_size=16, target_alpha=0.90, seed=11)

        st_low = lab4_4.speculative_decode(t_low, d_low, [0], max_new_tokens=600, lookahead_k=k, seed=5)
        st_high = lab4_4.speculative_decode(t_high, d_high, [0], max_new_tokens=600, lookahead_k=k, seed=5)

        assert len(st_low.tokens_generated) == 600
        assert len(st_high.tokens_generated) == 600

        # Higher acceptance rate yields strictly fewer target forward calls & more tokens/verify
        assert st_high.target_forward_calls < st_low.target_forward_calls
        assert st_high.tokens_per_target_call > st_low.tokens_per_target_call

        # Empirical tokens per verify closely matches analytical (1 - alpha^(K+1)) / (1 - alpha)
        theo_low = lab4_4.analytical_expected_tokens_per_step(a_low, k)
        theo_high = lab4_4.analytical_expected_tokens_per_step(a_high, k)
        assert abs(st_low.tokens_per_target_call - theo_low) / theo_low < 0.15
        assert abs(st_high.tokens_per_target_call - theo_high) / theo_high < 0.15

        # Perfect self-draft (alpha == 1.0) gets exact K+1 tokens per target call!
        st_perfect = lab4_4.speculative_decode(t_high, t_high, [0], max_new_tokens=50, lookahead_k=4, seed=1)
        assert st_perfect.acceptance_rate == 1.0
        assert st_perfect.target_forward_calls == 10  # 50 / (4 + 1) = 10 calls!

    def test_pytorch_tiny_transformer_and_mtp_head(self):
        torch.manual_seed(0)
        target = lab4_4.TinyCausalTransformer(vocab_size=32, d_model=48, n_heads=4, n_layers=2).eval()
        mtp = lab4_4.DeepSeekStyleMTPHead(target, num_mtp_depths=3).eval()

        prompt = [1, 4, 9, 2]
        st_ar = lab4_4.autoregressive_decode(target, prompt, max_new_tokens=12, seed=42)
        st_spec = lab4_4.speculative_decode(target, target, prompt, max_new_tokens=12, lookahead_k=3, seed=42)
        assert len(st_ar.tokens_generated) == 12
        assert len(st_spec.tokens_generated) == 12
        assert st_spec.target_forward_calls == 3  # 12 / (3 + 1)

        h = target.forward_hidden(torch.tensor([prompt], dtype=torch.long))[0, -1]
        drafts, probs = mtp.draft_k_tokens(h, first_token=prompt[-1])
        assert len(drafts) == 3
        assert len(probs) == 3
        assert all(0 <= tok < 32 for tok in drafts)


# =============================================================================
# Lab 4.5: PD Disaggregation & MoE EP Load Balancing (EPLB) Tests
# =============================================================================


class TestLab45PDDisaggAndMoEEPLB:
    def test_pd_disagg_ratio_adapts_to_rag_vs_cot_and_beats_colocated(self):
        rag = lab4_5.WorkloadSLA("RAG", prompt_len=4096, output_len=128, ttft_sla_ms=1000.0, tpot_sla_ms=65.0)
        cot = lab4_5.WorkloadSLA("CoT", prompt_len=512, output_len=2048, ttft_sla_ms=500.0, tpot_sla_ms=65.0)

        coloc_rag = lab4_5.evaluate_colocated_cluster(8, lab4_5.LLAMA3_70B_FP8_GQA, rag)
        best_rag, _ = lab4_5.optimize_pd_ratio(8, lab4_5.LLAMA3_70B_FP8_GQA, rag, lab4_5.NVLINK_INTERCONNECT)
        best_cot, _ = lab4_5.optimize_pd_ratio(8, lab4_5.LLAMA3_70B_FP8_GQA, cot, lab4_5.NVLINK_INTERCONNECT)

        # Disaggregation beats colocated cluster Goodput on strict SLA mixed workload
        assert best_rag.cluster_goodput_qps > coloc_rag.cluster_goodput_qps
        # RAG (prefill-heavy) allocates MORE Prefill GPUs than CoT (decode-heavy)!
        assert best_rag.num_prefill_gpus > best_cot.num_prefill_gpus
        assert best_cot.num_decode_gpus > best_rag.num_decode_gpus

        # NVLink transfers KV strictly faster than RDMA, and MLA transfers strictly faster than GQA
        nv_ms = lab4_5.estimate_kv_transfer_ms(4096, lab4_5.LLAMA3_70B_FP8_GQA, lab4_5.NVLINK_INTERCONNECT)
        ib_ms = lab4_5.estimate_kv_transfer_ms(4096, lab4_5.LLAMA3_70B_FP8_GQA, lab4_5.RDMA_IB_INTERCONNECT)
        mla_ms = lab4_5.estimate_kv_transfer_ms(4096, lab4_5.DEEPSEEK_V3_MLA_PROFILE, lab4_5.RDMA_IB_INTERCONNECT)
        assert nv_ms < ib_ms
        assert mla_ms < ib_ms * 0.4

    def test_sparse_moe_and_deepseek_eplb_balance_and_equivalence(self):
        torch.manual_seed(0)
        moe = lab4_5.SparseMoELayer(d_model=32, d_ff=64, num_experts=16, top_k=2).eval()
        x = torch.randn(24, 32)
        idx, weights = moe.route(x)

        y_sparse, counts = moe(x, forced_indices=idx, forced_weights=weights)
        y_ref = lab4_5.dense_moe_reference(moe, x, idx, weights)
        assert (y_sparse - y_ref).abs().max().item() < 1e-5
        assert int(counts.sum().item()) == 24 * 2

        # Skewed routing across 32 experts on 8 EP GPUs
        idx_skew, _ = lab4_5.generate_zipfian_routing(
            num_tokens=4096, num_experts=32, top_k=2, zipf_skew=1.35, seed=42
        )
        loads = np.bincount(idx_skew.reshape(-1).numpy(), minlength=32)

        static_p = lab4_5.build_static_ep_placement(num_experts=32, ep_size=8)
        eplb_p = lab4_5.build_deepseek_eplb_placement(loads, ep_size=8, num_redundant_slots=8)

        m_static = lab4_5.simulate_ep_step("static", idx_skew, static_p)
        m_eplb = lab4_5.simulate_ep_step("eplb", idx_skew, eplb_p)

        # EPLB dramatically cuts load imbalance and straggler EP step latency!
        assert m_eplb.imbalance_ratio < m_static.imbalance_ratio * 0.65
        assert m_eplb.imbalance_ratio < 1.35
        assert m_eplb.total_ep_step_ms < m_static.total_ep_step_ms

        # Verify EPLB replica forward pass is numerically identical to SparseMoELayer
        eplb_16 = lab4_5.build_deepseek_eplb_placement(
            counts.numpy().astype(np.float64) + 1.0, ep_size=4, num_redundant_slots=4
        )
        y_eplb = lab4_5.forward_moe_with_eplb(moe, x, idx, weights, eplb_16)
        assert (y_sparse - y_eplb).abs().max().item() < 1e-5


# =============================================================================
# Lab 4.6: Tier-2 Colab & Tier-3 RTX PRO 6000 Script AST & Helper Verification
# =============================================================================


class TestLab46GPUBenchmarkScripts:
    @pytest.mark.parametrize(
        "script_name",
        [
            "rtx_pro_6000_vllm_sglang_bench.py",
            "colab_inference_quickstart.py",
        ],
    )
    def test_gpu_scripts_parse_cleanly_with_ast(self, script_name):
        path = LAB_DIR / script_name
        assert path.exists(), f"Missing script: {path}"
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        assert len(tree.body) > 0

    def test_rtx_pro_6000_command_generators_and_metrics_summary(self):
        preset = rtx_bench.RTX_PRO_6000_MODELS["qwen2.5-32b-fp8"]
        budget = rtx_bench.estimate_96gb_vram_budget(preset)
        assert budget["kv_pool_gb"] > 45.0
        assert budget["max_concurrent_4k_seqs"] > 50.0

        vllm_cmds = rtx_bench.build_vllm_v1_commands(preset)
        sglang_cmds = rtx_bench.build_sglang_commands(preset)
        assert any("--enable-chunked-prefill" in c for c in vllm_cmds.values())
        assert any("--enable-prefix-caching" in c for c in vllm_cmds.values())
        assert any("--quantization fp8" in c for c in vllm_cmds.values())
        assert any("sglang.launch_server" in c for c in sglang_cmds.values())

        fake_runs = [
            rtx_bench.StreamRequestMetrics(
                req_id=i, ok=True, ttft_ms=120.0 + i * 5.0, e2e_ms=1120.0, output_tokens=64, itls_ms=[15.0] * 63
            )
            for i in range(8)
        ]
        summary = rtx_bench.summarize_benchmark_run(
            label="unit_test", model=preset.hf_id, concurrency=4, results=fake_runs, total_wall_s=2.0
        )
        assert summary["ok_requests"] == 8
        assert summary["failed_requests"] == 0
        assert summary["out_tok_per_s"] == 256.0
        assert summary["goodput_req_per_s"] == 4.0
