"""Lab 4.4: Exact Lossless Speculative Decoding (Leviathan/Chen) & DeepSeek-V3 Style MTP.

Implements from scratch in PyTorch:
  1. Exact Leviathan / Chen Lossless Speculative Sampling:
       - Acceptance probability:  alpha(x) = min(1, p(x) / q(x))
       - Residual correction:     p'(x)    = norm(max(0, p(x) - q(x)))
       - Bonus token from p_{K+1} when all K draft tokens are accepted
  2. Statistical Goodness-of-Fit Verification:
       - Verifies BOTH single-token marginal AND joint 2-token sequence distributions
         match target-only autoregressive sampling (TVD + exact Pearson Chi-Squared p-value)
         even when draft q is deliberately mismatched from target p!
  3. Runnable PyTorch `TinyCausalTransformer` + DeepSeek-V3 style `MTPHead`:
       - Single parallel target verification forward pass over K+1 positions
       - Sweeps acceptance rate alpha & lookahead K, comparing empirical tokens/verify
         against analytical E[tokens] = (1 - alpha^(K+1)) / (1 - alpha) and wall-clock
         speedup for standalone Draft Model vs lightweight MTP Head!

Run standalone:
    python lab4_4_speculative_decoding_mtp.py
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Protocol, Tuple
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# Pure-Python Exact Chi-Squared Survival Function (zero scipy dependency)
# =============================================================================


def _regularized_gamma_p(a: float, x: float) -> float:
    """Lower regularized incomplete gamma P(a, x) via series expansion (x < a + 1)."""
    if x <= 0.0:
        return 0.0
    ap = a
    term = 1.0 / a
    total = term
    for _ in range(200):
        ap += 1.0
        term *= x / ap
        total += term
        if abs(term) < abs(total) * 1e-12:
            break
    return total * math.exp(-x + a * math.log(x) - math.lgamma(a))


def _regularized_gamma_q(a: float, x: float) -> float:
    """Upper regularized incomplete gamma Q(a, x) via Lentz continued fraction (x >= a + 1)."""
    if x <= 0.0:
        return 1.0
    fpmin = 1e-30
    b = x + 1.0 - a
    c = 1.0 / fpmin
    d = 1.0 / b
    h = d
    for i in range(1, 200):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < fpmin:
            d = fpmin
        c = b + an / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-12:
            break
    return math.exp(-x + a * math.log(x) - math.lgamma(a)) * h


def chi2_survival_pvalue(chi2_stat: float, df: int) -> float:
    """Exact survival function P(Chi2_df >= chi2_stat) = Q(df / 2, chi2_stat / 2)."""
    if df <= 0:
        raise ValueError("Degrees of freedom df must be positive.")
    if chi2_stat <= 0.0:
        return 1.0
    a = 0.5 * df
    x = 0.5 * chi2_stat
    if x < a + 1.0:
        return max(0.0, min(1.0, 1.0 - _regularized_gamma_p(a, x)))
    return max(0.0, min(1.0, _regularized_gamma_q(a, x)))


# =============================================================================
# Core Exact Leviathan / Chen Speculative Sampling Primitives
# =============================================================================


def residual_distribution(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Compute exact residual distribution `norm(max(0, p - q))` for rejection resampling."""
    diff = torch.clamp(p - q, min=0.0)
    total = diff.sum()
    if float(total.item()) <= 1e-12:
        # Degenerate numerical case when p == q everywhere; fallback safely to p
        return p / p.sum().clamp(min=1e-12)
    return diff / total


def sample_categorical(probs: torch.Tensor, generator: Optional[torch.Generator] = None) -> int:
    """Sample a single token index from a 1D probability vector."""
    probs_f = probs.float().clamp(min=0.0)
    probs_f = probs_f / probs_f.sum().clamp(min=1e-12)
    idx = torch.multinomial(probs_f, num_samples=1, generator=generator)
    return int(idx.item())


def speculative_verify_block(
    draft_tokens: List[int],
    draft_probs: List[torch.Tensor],
    target_probs: List[torch.Tensor],
    generator: Optional[torch.Generator] = None,
) -> Tuple[List[int], int]:
    """Exact Leviathan/Chen rejection-sampling verification for a block of K draft tokens.

    Args:
        draft_tokens: `[x_1, ..., x_K]` sampled autoregressively from draft model.
        draft_probs: `[q_1, ..., q_K]` probability vectors (each shape `[V]`).
        target_probs: `[p_1, ..., p_K, p_{K+1}]` computed in ONE parallel target forward pass.
        generator: Optional torch.Generator for reproducibility.

    Returns:
        `(emitted_tokens, num_draft_accepted)` where `1 <= len(emitted_tokens) <= K + 1`.
    """
    k = len(draft_tokens)
    assert len(draft_probs) == k
    assert len(target_probs) == k + 1

    emitted: List[int] = []
    accepted = 0

    for i in range(k):
        tok = draft_tokens[i]
        p_x = float(target_probs[i][tok].item())
        q_x = float(draft_probs[i][tok].item())

        u = float(torch.rand((), generator=generator).item())
        # Equivalent to u <= min(1, p_x / q_x), safe when q_x == 0
        if u * q_x <= p_x:
            emitted.append(tok)
            accepted += 1
        else:
            p_res = residual_distribution(target_probs[i], draft_probs[i])
            corr_tok = sample_categorical(p_res, generator=generator)
            emitted.append(corr_tok)
            return emitted, accepted

    # All K draft tokens accepted -> sample bonus token from p_{K+1}
    bonus_tok = sample_categorical(target_probs[k], generator=generator)
    emitted.append(bonus_tok)
    return emitted, accepted


# =============================================================================
# Autoregressive Models: Fast Markov LM (for exact statistical tests) + PyTorch Transformer/MTP
# =============================================================================


class CausalModelProtocol(Protocol):
    vocab_size: int

    def forward_probs(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Given `[1, T]` token IDs, return next-token probabilities `[T, V]`."""
        ...


class MarkovCausalLM:
    """Fast exact 1st-order Markov LM for high-N statistical lossless verification."""

    def __init__(self, transition_matrix: torch.Tensor) -> None:
        # Row i is P(next_token | prev_token = i), shape [V, V]
        assert transition_matrix.ndim == 2
        assert transition_matrix.shape[0] == transition_matrix.shape[1]
        self.transition = transition_matrix.float()
        self.vocab_size = int(transition_matrix.shape[0])

    def forward_probs(self, token_ids: torch.Tensor) -> torch.Tensor:
        # token_ids: [1, T] -> returns [T, V]
        return self.transition[token_ids[0]]


class TinyCausalTransformer(nn.Module):
    """Lightweight PyTorch causal Transformer LM runnable in milliseconds on Mac CPU."""

    def __init__(
        self,
        vocab_size: int = 64,
        d_model: int = 96,
        n_heads: int = 4,
        n_layers: int = 3,
        max_seq_len: int = 256,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_seq_len = max_seq_len

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(
            encoder_layer, num_layers=n_layers, enable_nested_tensor=False
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward_hidden(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Return final hidden states `[B, T, d_model]` with strict causal masking."""
        bsz, seq_len = token_ids.shape
        pos = torch.arange(seq_len, device=token_ids.device).unsqueeze(0).expand(bsz, seq_len)
        x = self.tok_emb(token_ids) + self.pos_emb(pos)
        causal_mask = torch.triu(
            torch.full((seq_len, seq_len), float("-inf"), device=token_ids.device), diagonal=1
        )
        h = self.blocks(x, mask=causal_mask)
        return self.ln_f(h)

    @torch.no_grad()
    def forward_probs(self, token_ids: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
        """Return next-token probabilities `[T, V]` for a `[1, T]` sequence."""
        h = self.forward_hidden(token_ids)
        logits = self.lm_head(h[0]) / max(temperature, 1e-6)
        return F.softmax(logits, dim=-1)


class DeepSeekStyleMTPHead(nn.Module):
    """DeepSeek-V3 style sequential Multi-Token Prediction (MTP) drafting module.

    Given target hidden state `h_t` and predicted token `x_{t+1}`, each lightweight
    MTP depth projects `[RMSNorm(h), Embed(x)] -> h_next -> logits` without needing
    a separate heavyweight draft model or a second KV cache!
    """

    def __init__(self, target_model: TinyCausalTransformer, num_mtp_depths: int = 3) -> None:
        super().__init__()
        d = target_model.d_model
        self.target_model = target_model
        self.num_mtp_depths = num_mtp_depths
        self.projs = nn.ModuleList([nn.Linear(2 * d, d) for _ in range(num_mtp_depths)])
        self.norms = nn.ModuleList([nn.LayerNorm(d) for _ in range(num_mtp_depths)])

    @torch.no_grad()
    def draft_k_tokens(
        self,
        last_hidden: torch.Tensor,
        first_token: int,
        temperature: float = 1.0,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[List[int], List[torch.Tensor]]:
        """Draft `num_mtp_depths` future tokens sequentially from target hidden state."""
        h_cur = last_hidden  # [d_model]
        tok_cur = first_token
        draft_tokens: List[int] = []
        draft_probs: List[torch.Tensor] = []

        for depth in range(self.num_mtp_depths):
            emb = self.target_model.tok_emb.weight[tok_cur]
            fused = torch.cat([self.norms[depth](h_cur), emb], dim=-1)
            h_cur = F.gelu(self.projs[depth](fused))
            logits = self.target_model.lm_head(h_cur) / max(temperature, 1e-6)
            probs = F.softmax(logits, dim=-1)
            next_tok = sample_categorical(probs, generator=generator)
            draft_tokens.append(next_tok)
            draft_probs.append(probs)
            tok_cur = next_tok

        return draft_tokens, draft_probs


# =============================================================================
# Full Autoregressive vs. Speculative Decode Drivers & Analytics
# =============================================================================


@dataclass
class DecodeStats:
    tokens_generated: List[int]
    target_forward_calls: int
    draft_forward_calls: int
    total_draft_proposed: int
    total_draft_accepted: int
    wall_time_ms: float

    @property
    def acceptance_rate(self) -> float:
        return self.total_draft_accepted / max(self.total_draft_proposed, 1)

    @property
    def tokens_per_target_call(self) -> float:
        return len(self.tokens_generated) / max(self.target_forward_calls, 1)


def autoregressive_decode(
    target_model: CausalModelProtocol,
    prompt_ids: List[int],
    max_new_tokens: int,
    seed: int = 0,
) -> DecodeStats:
    """Standard target-only autoregressive decoding (1 target forward call per token)."""
    gen = torch.Generator().manual_seed(seed)
    seq = list(prompt_ids)
    generated: List[int] = []
    t0 = time.perf_counter()

    for _ in range(max_new_tokens):
        inp = torch.tensor([seq], dtype=torch.long)
        p_next = target_model.forward_probs(inp)[-1]
        tok = sample_categorical(p_next, generator=gen)
        seq.append(tok)
        generated.append(tok)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return DecodeStats(
        tokens_generated=generated,
        target_forward_calls=max_new_tokens,
        draft_forward_calls=0,
        total_draft_proposed=0,
        total_draft_accepted=0,
        wall_time_ms=elapsed_ms,
    )


def speculative_decode(
    target_model: CausalModelProtocol,
    draft_model: CausalModelProtocol,
    prompt_ids: List[int],
    max_new_tokens: int,
    lookahead_k: int = 4,
    seed: int = 0,
) -> DecodeStats:
    """Exact lossless speculative decoding with parallel K+1 target verification."""
    gen = torch.Generator().manual_seed(seed)
    seq = list(prompt_ids)
    generated: List[int] = []
    target_calls = 0
    draft_calls = 0
    total_proposed = 0
    total_accepted = 0
    t0 = time.perf_counter()

    while len(generated) < max_new_tokens:
        k = min(lookahead_k, max_new_tokens - len(generated))

        # 1) Draft K tokens sequentially using the fast draft model
        draft_seq = list(seq)
        draft_tokens: List[int] = []
        draft_probs: List[torch.Tensor] = []
        for _ in range(k):
            inp_d = torch.tensor([draft_seq], dtype=torch.long)
            q_next = draft_model.forward_probs(inp_d)[-1]
            d_tok = sample_categorical(q_next, generator=gen)
            draft_tokens.append(d_tok)
            draft_probs.append(q_next)
            draft_seq.append(d_tok)
            draft_calls += 1

        # 2) ONE parallel target forward pass over [seq, draft_1, ..., draft_k]
        inp_t = torch.tensor([draft_seq], dtype=torch.long)
        all_target_probs = target_model.forward_probs(inp_t)
        target_calls += 1

        # Positions len(seq)-1 .. len(seq)+k-1 predict draft_1 .. draft_k and bonus token k+1
        start_pos = len(seq) - 1
        verify_probs = [all_target_probs[start_pos + i] for i in range(k + 1)]

        # 3) Exact Leviathan/Chen rejection sampling + residual/bonus token
        emitted, accepted = speculative_verify_block(
            draft_tokens, draft_probs, verify_probs, generator=gen
        )
        total_proposed += k
        total_accepted += accepted

        for tok in emitted:
            if len(generated) < max_new_tokens:
                seq.append(tok)
                generated.append(tok)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return DecodeStats(
        tokens_generated=generated,
        target_forward_calls=target_calls,
        draft_forward_calls=draft_calls,
        total_draft_proposed=total_proposed,
        total_draft_accepted=total_accepted,
        wall_time_ms=elapsed_ms,
    )


def analytical_expected_tokens_per_step(alpha: float, k: int) -> float:
    """Closed-form expected emitted tokens per target verification step (Leviathan et al.)."""
    if abs(1.0 - alpha) < 1e-9:
        return float(k + 1)
    return (1.0 - alpha ** (k + 1)) / (1.0 - alpha)


def analytical_wallclock_speedup(alpha: float, k: int, cost_ratio_c: float) -> float:
    """Expected wall-clock speedup = E[tokens] / (c * K + 1), where c = t_draft / t_target."""
    return analytical_expected_tokens_per_step(alpha, k) / (cost_ratio_c * k + 1.0)


def build_aligned_markov_pair(
    vocab_size: int = 12,
    target_alpha: float = 0.70,
    seed: int = 42,
) -> Tuple[MarkovCausalLM, MarkovCausalLM, float]:
    """Construct target & draft Markov LMs with a controlled expected acceptance rate.

    Mixes target distribution with a shifted perturbation: `q = mix * p + (1 - mix) * p_shift`.
    """
    gen = torch.Generator().manual_seed(seed)
    logits = torch.randn((vocab_size, vocab_size), generator=gen) * 1.4
    p_mat = F.softmax(logits, dim=-1)
    p_shift = torch.roll(p_mat, shifts=1, dims=-1)

    # Binary search mixing coefficient so mean overlap sum_v min(p, q) ~= target_alpha
    lo, hi = 0.0, 1.0
    q_mat = p_mat
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        cand = mid * p_mat + (1.0 - mid) * p_shift
        overlap = float(torch.minimum(p_mat, cand).sum(dim=-1).mean().item())
        if overlap < target_alpha:
            lo = mid
        else:
            hi = mid
        q_mat = cand

    actual_alpha = float(torch.minimum(p_mat, q_mat).sum(dim=-1).mean().item())
    return MarkovCausalLM(p_mat), MarkovCausalLM(q_mat), actual_alpha


@dataclass(frozen=True)
class GoodnessOfFitReport:
    num_trials: int
    tvd: float
    chi2_stat: float
    df: int
    p_value: float
    empirical_acceptance: float


def run_statistical_equivalence_test(
    vocab_size: int = 10,
    num_trials: int = 15000,
    lookahead_k: int = 3,
    seed: int = 123,
) -> Tuple[GoodnessOfFitReport, GoodnessOfFitReport]:
    """Verify exact lossless equivalence on (1) 1-step marginal and (2) 2-token joint distribution."""
    target_lm, draft_lm, _ = build_aligned_markov_pair(
        vocab_size=vocab_size, target_alpha=0.55, seed=seed
    )
    gen = torch.Generator().manual_seed(seed + 1)
    start_tok = 0

    # 1) Single-step marginal check: exact p(x_1 | x_0) vs speculative sampling
    p_true = target_lm.transition[start_tok]
    q_draft = draft_lm.transition[start_tok]
    counts_1 = np.zeros(vocab_size, dtype=np.int64)
    accepted_1 = 0
    for _ in range(num_trials):
        d_tok = sample_categorical(q_draft, generator=gen)
        emitted, acc = speculative_verify_block(
            [d_tok], [q_draft], [p_true, p_true], generator=gen
        )
        counts_1[emitted[0]] += 1
        accepted_1 += acc

    exp_1 = p_true.numpy() * num_trials
    emp_1 = counts_1 / num_trials
    tvd_1 = 0.5 * float(np.abs(emp_1 - p_true.numpy()).sum())
    chi2_1 = float(np.sum((counts_1 - exp_1) ** 2 / np.maximum(exp_1, 1e-9)))
    pval_1 = chi2_survival_pvalue(chi2_1, df=vocab_size - 1)
    report_1 = GoodnessOfFitReport(
        num_trials=num_trials,
        tvd=tvd_1,
        chi2_stat=chi2_1,
        df=vocab_size - 1,
        p_value=pval_1,
        empirical_acceptance=accepted_1 / num_trials,
    )

    # 2) Joint 2-token sequence distribution P(x_1, x_2 | x_0) with multi-token speculative decode
    small_v = 5
    t_small, d_small, _ = build_aligned_markov_pair(
        vocab_size=small_v, target_alpha=0.55, seed=seed + 7
    )
    n_seq = num_trials // 2
    joint_counts = np.zeros((small_v, small_v), dtype=np.int64)
    total_acc_2 = 0
    total_prop_2 = 0

    for trial in range(n_seq):
        stats = speculative_decode(
            t_small, d_small, prompt_ids=[0], max_new_tokens=2, lookahead_k=lookahead_k, seed=seed + 1000 + trial
        )
        x1, x2 = stats.tokens_generated[0], stats.tokens_generated[1]
        joint_counts[x1, x2] += 1
        total_acc_2 += stats.total_draft_accepted
        total_prop_2 += stats.total_draft_proposed

    # Exact joint probability matrix P(x1 | 0) * P(x2 | x1)
    p1 = t_small.transition[0].numpy()  # [V]
    p_joint = p1[:, None] * t_small.transition.numpy()  # [V, V]
    flat_true = p_joint.reshape(-1)
    flat_obs = joint_counts.reshape(-1)
    flat_exp = flat_true * n_seq
    tvd_2 = 0.5 * float(np.abs(flat_obs / n_seq - flat_true).sum())
    chi2_2 = float(np.sum((flat_obs - flat_exp) ** 2 / np.maximum(flat_exp, 1e-9)))
    pval_2 = chi2_survival_pvalue(chi2_2, df=small_v * small_v - 1)
    report_2 = GoodnessOfFitReport(
        num_trials=n_seq,
        tvd=tvd_2,
        chi2_stat=chi2_2,
        df=small_v * small_v - 1,
        p_value=pval_2,
        empirical_acceptance=total_acc_2 / max(total_prop_2, 1),
    )

    return report_1, report_2


def main() -> None:
    print("=== Lab 4.4 Part A: Lossless Speculative Decoding Statistical Verification ===")
    rep1, rep2 = run_statistical_equivalence_test(vocab_size=10, num_trials=15000, lookahead_k=3)
    print(
        f"1-token marginal (N={rep1.num_trials:,}, alpha={rep1.empirical_acceptance:.3f}): "
        f"TVD={rep1.tvd:.4f}, chi2={rep1.chi2_stat:.2f} (df={rep1.df}), p={rep1.p_value:.4f}"
    )
    print(
        f"2-token joint seq (N={rep2.num_trials:,}, alpha={rep2.empirical_acceptance:.3f}): "
        f"TVD={rep2.tvd:.4f}, chi2={rep2.chi2_stat:.2f} (df={rep2.df}), p={rep2.p_value:.4f}"
    )

    print("\n=== Lab 4.4 Part B: Acceptance Rate (alpha) & Lookahead (K) Speedup Sweep ===")
    print(
        f"{'alpha':>6} | {'K':>2} | {'Emp Tok/Verify':>14} | {'Theory E[Tok]':>13} | "
        f"{'Target Calls':>12} | {'Draft c=0.12':>12} | {'MTP c=0.02':>10}"
    )
    print("-" * 85)
    for alpha in [0.40, 0.65, 0.85, 0.95]:
        t_lm, d_lm, actual_a = build_aligned_markov_pair(vocab_size=16, target_alpha=alpha, seed=42)
        for k in [2, 5]:
            st = speculative_decode(t_lm, d_lm, prompt_ids=[0], max_new_tokens=400, lookahead_k=k, seed=7)
            theo = analytical_expected_tokens_per_step(actual_a, k)
            sp_draft = analytical_wallclock_speedup(actual_a, k, cost_ratio_c=0.12)
            sp_mtp = analytical_wallclock_speedup(actual_a, k, cost_ratio_c=0.02)
            print(
                f"{actual_a:6.3f} | {k:2d} | {st.tokens_per_target_call:14.2f} | "
                f"{theo:13.2f} | {st.target_forward_calls:4d} / 400   | "
                f"{sp_draft:10.2f}x | {sp_mtp:9.2f}x"
            )

    print("\n=== Lab 4.4 Part C: PyTorch TinyCausalTransformer + DeepSeek-V3 MTP Head ===")
    torch.manual_seed(0)
    target_tf = TinyCausalTransformer(vocab_size=64, d_model=96, n_heads=4, n_layers=3).eval()
    draft_tf = TinyCausalTransformer(vocab_size=64, d_model=32, n_heads=2, n_layers=1).eval()
    mtp = DeepSeekStyleMTPHead(target_tf, num_mtp_depths=3).eval()

    prompt = [1, 5, 12, 7]
    ar_stats = autoregressive_decode(target_tf, prompt, max_new_tokens=24, seed=42)
    spec_stats = speculative_decode(
        target_tf, target_tf, prompt, max_new_tokens=24, lookahead_k=4, seed=42
    )
    h_last = target_tf.forward_hidden(torch.tensor([prompt], dtype=torch.long))[0, -1]
    mtp_drafts, _ = mtp.draft_k_tokens(h_last, first_token=prompt[-1])
    print(f"Target-only AR calls for 24 tokens:      {ar_stats.target_forward_calls} calls ({ar_stats.wall_time_ms:.1f} ms)")
    print(
        f"Speculative (self-draft K=4, alpha=1.0): {spec_stats.target_forward_calls} calls "
        f"({spec_stats.tokens_per_target_call:.2f} tok/verify, {spec_stats.wall_time_ms:.1f} ms)"
    )
    print(f"DeepSeek-V3 MTPHead drafted 3 speculative tokens: {mtp_drafts}")


if __name__ == "__main__":
    main()
