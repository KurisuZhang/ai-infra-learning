"""
Hardware & LLM Model Specifications (2025-2026)
=============================================
硬件规格与现代大模型架构预设库。

覆盖三层实验环境与数据中心主流 GPU：
- Tier 1: Local Mac (Apple Silicon M-series, 统一内存架构)
- Tier 2: Google Colab Free/Pro GPU (T4 16GB / L4 24GB)
- Tier 3: Personal NVIDIA RTX PRO 6000 Blackwell (96GB GDDR7 ECC, SM120, 原生 FP8/FP4)
- Reference Datacenter GPUs: NVIDIA A100 SXM4 (80GB), NVIDIA H100 SXM5 (80GB), NVIDIA B200 (192GB)

注：算力数值均采用 **Dense (稠密无结构化稀疏) Tensor Core 峰值 TFLOPS**，
因为实际 LLM 推理/训练极少能跑满 2:4 Structured Sparsity 标称值。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional


@dataclass(frozen=True)
class GPUSpec:
    """单卡 GPU 关键硬件规格（用于 Roofline 量化分析与显存预算）."""

    name: str
    arch: str
    sm_version: str
    tier: str
    vram_gb: float
    mem_bandwidth_gb_s: float  # HBM / GDDR / Unified Memory 带宽 (GB/s)
    fp32_tflops: float         # FP32 SIMT/CUDA Core 峰值算力 (TFLOPS)
    bf16_tflops: float         # BF16/FP16 Dense Tensor Core 峰值算力 (TFLOPS)
    fp8_tflops: Optional[float]  # FP8 Dense Tensor Core 峰值算力 (None 表示不支持原生 FP8)
    fp4_tflops: Optional[float]  # FP4 Dense Tensor Core 峰值算力 (Blackwell 原生支持)
    interconnect_gb_s: float   # 卡间互联双向带宽 (NVLink 或 PCIe, GB/s)
    sram_kb_per_sm: float      # 每 SM 共享内存/L1 容量 (KB), 影响 FlashAttention Tiling
    tdp_watts: int
    notes: str = ""

    def peak_tflops(self, precision: str = "bf16") -> float:
        """返回指定计算精度下的 Dense 峰值算力 (TFLOPS).

        对于 W4A16 (INT4 权重、BF16/FP16 激活计算)，计算本身在 BF16/FP16 Tensor Core 完成，
        仅访存读取 0.5 Bytes/param。
        """
        p = precision.lower()
        if p in ("fp32",):
            return self.fp32_tflops
        if p in ("bf16", "fp16", "w4a16", "int4_w4a16"):
            return self.bf16_tflops
        if p in ("fp8", "w8a8_fp8", "int8"):
            if self.fp8_tflops is not None:
                return self.fp8_tflops
            # 不支持原生 FP8 的卡（如 A100/T4）回退到 FP16/BF16 Tensor Core 算力
            return self.bf16_tflops
        if p in ("fp4", "nvfp4"):
            if self.fp4_tflops is not None:
                return self.fp4_tflops
            if self.fp8_tflops is not None:
                return self.fp8_tflops
            return self.bf16_tflops
        raise ValueError(f"Unsupported precision: {precision}")

    def ridge_point(self, precision: str = "bf16") -> float:
        """硬件 Roofline 拐点 (Ridge Point, 单位: FLOPs / Byte).

        当算子或请求的算术强度 AI < ridge_point 时为 Memory-Bound（访存受限）；
        当 AI >= ridge_point 时为 Compute-Bound（计算受限）。

        公式: Ridge Point = (Peak_TFLOPS * 1e12) / (Mem_BW_GB_s * 1e9)
                         = Peak_TFLOPS * 1000 / Mem_BW_GB_s
        """
        return (self.peak_tflops(precision) * 1000.0) / self.mem_bandwidth_gb_s


@dataclass(frozen=True)
class ModelSpec:
    """现代大语言模型架构参数规格（支持 Dense GQA 与 DeepSeek-V3 风格 MLA + MoE）."""

    name: str
    n_layers: int
    d_model: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    d_ff: int
    vocab_size: int
    # MoE 相关配置
    is_moe: bool = False
    n_dense_layers: int = 0
    n_routed_experts: int = 0
    top_k_experts: int = 1
    n_shared_experts: int = 0
    moe_d_ff: int = 0
    # DeepSeek MLA (Multi-Head Latent Attention) 相关配置
    use_mla: bool = False
    q_lora_rank: int = 0
    kv_lora_rank: int = 0
    qk_nope_head_dim: int = 0
    qk_rope_head_dim: int = 0
    v_head_dim: int = 0
    # 词表是否共享 embedding / lm_head
    tie_word_embeddings: bool = False
    max_seq_len: int = 131072
    notes: str = ""

    @property
    def total_params(self) -> int:
        """估算模型总参数量（精确按投影矩阵公式计算）."""
        emb = self.vocab_size * self.d_model * (1 if self.tie_word_embeddings else 2)

        if self.use_mla:
            # MLA 每层投影: Q_a (d -> r_q), Q_b (r_q -> h*(d_nope + d_rope)),
            # KV_a (d -> r_kv + d_rope), KV_b (r_kv -> h*(d_nope + d_v)), O (h*d_v -> d)
            attn_per_layer = (
                self.d_model * self.q_lora_rank
                + self.q_lora_rank * self.n_heads * (self.qk_nope_head_dim + self.qk_rope_head_dim)
                + self.d_model * (self.kv_lora_rank + self.qk_rope_head_dim)
                + self.kv_lora_rank * self.n_heads * (self.qk_nope_head_dim + self.v_head_dim)
                + self.n_heads * self.v_head_dim * self.d_model
            )
        else:
            # 标准 GQA: Q, K, V, O
            attn_per_layer = (
                self.d_model * (self.n_heads * self.head_dim)
                + 2 * self.d_model * (self.n_kv_heads * self.head_dim)
                + (self.n_heads * self.head_dim) * self.d_model
            )

        # SwiGLU FFN 有 3 个矩阵: W_gate, W_up, W_down
        if self.is_moe:
            n_moe_layers = self.n_layers - self.n_dense_layers
            dense_ffn = 3 * self.d_model * self.d_ff
            moe_ffn_total = (
                (self.n_routed_experts + self.n_shared_experts) * 3 * self.d_model * self.moe_d_ff
                + self.d_model * self.n_routed_experts  # Router gate
            )
            ffn_total = self.n_dense_layers * dense_ffn + n_moe_layers * moe_ffn_total
        else:
            ffn_total = self.n_layers * 3 * self.d_model * self.d_ff

        norms = (2 * self.n_layers + 1) * self.d_model
        return emb + self.n_layers * attn_per_layer + ffn_total + norms

    @property
    def active_params(self) -> int:
        """每个 Token 前向推理实际激活的参数量（Dense 模型等于 total_params，MoE 远小于 total_params）."""
        if not self.is_moe:
            return self.total_params

        emb = self.vocab_size * self.d_model * (1 if self.tie_word_embeddings else 2)
        if self.use_mla:
            attn_per_layer = (
                self.d_model * self.q_lora_rank
                + self.q_lora_rank * self.n_heads * (self.qk_nope_head_dim + self.qk_rope_head_dim)
                + self.d_model * (self.kv_lora_rank + self.qk_rope_head_dim)
                + self.kv_lora_rank * self.n_heads * (self.qk_nope_head_dim + self.v_head_dim)
                + self.n_heads * self.v_head_dim * self.d_model
            )
        else:
            attn_per_layer = (
                self.d_model * (self.n_heads * self.head_dim)
                + 2 * self.d_model * (self.n_kv_heads * self.head_dim)
                + (self.n_heads * self.head_dim) * self.d_model
            )

        n_moe_layers = self.n_layers - self.n_dense_layers
        dense_ffn = 3 * self.d_model * self.d_ff
        moe_ffn_active = (
            (self.top_k_experts + self.n_shared_experts) * 3 * self.d_model * self.moe_d_ff
            + self.d_model * self.n_routed_experts
        )
        norms = (2 * self.n_layers + 1) * self.d_model
        return emb + self.n_layers * attn_per_layer + self.n_dense_layers * dense_ffn + n_moe_layers * moe_ffn_active + norms

    def kv_cache_bytes_per_token(self, kv_dtype_bytes: float = 2.0) -> float:
        """单个 Token 在全部层中占用的 KV Cache 字节数.

        - 标准 GQA/MHA: n_layers * 2 (K和V) * n_kv_heads * head_dim * kv_dtype_bytes
        - DeepSeek MLA: n_layers * (kv_lora_rank + qk_rope_head_dim) * kv_dtype_bytes
          (仅缓存压缩后的潜在向量 c_t^{KV} 与解耦 RoPE 键 k_t^R，大幅压缩 90%+ 显存!)
        """
        if self.use_mla:
            return self.n_layers * (self.kv_lora_rank + self.qk_rope_head_dim) * kv_dtype_bytes
        return self.n_layers * 2 * self.n_kv_heads * self.head_dim * kv_dtype_bytes


GPU_SPECS: Dict[str, GPUSpec] = {
    "rtx_pro_6000": GPUSpec(
        name="NVIDIA RTX PRO 6000 Blackwell (96GB)",
        arch="Blackwell",
        sm_version="SM120",
        tier="Tier 3 (Personal Server)",
        vram_gb=96.0,
        mem_bandwidth_gb_s=1792.0,  # 512-bit GDDR7 ECC @ 28 Gbps
        fp32_tflops=125.0,
        bf16_tflops=500.0,   # Dense BF16/FP16 Tensor Core (~1000 w/ 2:4 sparsity)
        fp8_tflops=1000.0,   # Dense FP8 Tensor Core (~2000 w/ sparsity)
        fp4_tflops=2000.0,   # Dense NVFP4 Tensor Core (~4000 AI TOPS w/ sparsity)
        interconnect_gb_s=128.0,  # PCIe Gen5 x16 bidirectional
        sram_kb_per_sm=228.0,
        tdp_watts=600,
        notes="24,064 CUDA cores, 752 5th-gen Tensor Cores, 96GB GDDR7 ECC; single-GPU runs 70B FP8/INT4 or 32B BF16!",
    ),
    "h100_sxm": GPUSpec(
        name="NVIDIA H100 SXM5 (80GB)",
        arch="Hopper",
        sm_version="SM90",
        tier="Datacenter Reference",
        vram_gb=80.0,
        mem_bandwidth_gb_s=3350.0,  # HBM3
        fp32_tflops=67.0,
        bf16_tflops=989.0,   # Dense BF16 Tensor Core
        fp8_tflops=1979.0,   # Dense FP8 Tensor Core
        fp4_tflops=None,
        interconnect_gb_s=900.0,  # 4th-gen NVLink bidirectional
        sram_kb_per_sm=228.0,
        tdp_watts=700,
        notes="2024-2025 flagship datacenter GPU with TMA, WGMMA, and FP8 Transformer Engine.",
    ),
    "b200_sxm": GPUSpec(
        name="NVIDIA B200 SXM (192GB)",
        arch="Blackwell",
        sm_version="SM100",
        tier="Datacenter Reference",
        vram_gb=192.0,
        mem_bandwidth_gb_s=8000.0,  # HBM3e
        fp32_tflops=80.0,
        bf16_tflops=2250.0,
        fp8_tflops=4500.0,
        fp4_tflops=9000.0,
        interconnect_gb_s=1800.0,  # 5th-gen NVLink bidirectional
        sram_kb_per_sm=256.0,
        tdp_watts=1000,
        notes="2025-2026 datacenter Blackwell flagship with 8 TB/s HBM3e and native FP4.",
    ),
    "a100_sxm": GPUSpec(
        name="NVIDIA A100 SXM4 (80GB)",
        arch="Ampere",
        sm_version="SM80",
        tier="Datacenter Reference",
        vram_gb=80.0,
        mem_bandwidth_gb_s=2039.0,  # HBM2e
        fp32_tflops=19.5,
        bf16_tflops=312.0,
        fp8_tflops=None,
        fp4_tflops=None,
        interconnect_gb_s=600.0,  # 3rd-gen NVLink bidirectional
        sram_kb_per_sm=164.0,
        tdp_watts=400,
        notes="Classic Ampere datacenter GPU; no native FP8 Tensor Cores.",
    ),
    "l4": GPUSpec(
        name="NVIDIA L4 (24GB)",
        arch="Ada Lovelace",
        sm_version="SM89",
        tier="Tier 2 (Colab Pro)",
        vram_gb=24.0,
        mem_bandwidth_gb_s=300.0,
        fp32_tflops=30.3,
        bf16_tflops=121.0,
        fp8_tflops=242.0,
        fp4_tflops=None,
        interconnect_gb_s=64.0,
        sram_kb_per_sm=128.0,
        tdp_watts=72,
        notes="Colab Pro GPU; supports BF16 and native FP8, memory bandwidth is 300 GB/s.",
    ),
    "t4": GPUSpec(
        name="NVIDIA T4 (16GB)",
        arch="Turing",
        sm_version="SM75",
        tier="Tier 2 (Colab Free)",
        vram_gb=16.0,
        mem_bandwidth_gb_s=320.0,
        fp32_tflops=8.1,
        bf16_tflops=65.0,  # Note: T4 supports FP16 Tensor Core (no native BF16!)
        fp8_tflops=None,
        fp4_tflops=None,
        interconnect_gb_s=32.0,
        sram_kb_per_sm=64.0,
        tdp_watts=70,
        notes="Colab Free GPU; FP16 only (no BF16/FP8 Tensor Core), ideal for small Triton/7B-4bit labs.",
    ),
    "apple_m3_max": GPUSpec(
        name="Apple M3 Max (Unified 64GB)",
        arch="Apple Silicon",
        sm_version="Metal/MPS",
        tier="Tier 1 (Local Mac)",
        vram_gb=48.0,  # Effective GPU wired limit (~75% of 64GB unified RAM)
        mem_bandwidth_gb_s=400.0,
        fp32_tflops=14.2,
        bf16_tflops=28.4,
        fp8_tflops=None,
        fp4_tflops=None,
        interconnect_gb_s=400.0,
        sram_kb_per_sm=64.0,
        tdp_watts=60,
        notes="Local Apple Silicon reference; unified memory ideal for algorithm verification & quantized local runs.",
    ),
}


MODEL_SPECS: Dict[str, ModelSpec] = {
    "llama3_8b": ModelSpec(
        name="Llama-3-8B",
        n_layers=32,
        d_model=4096,
        n_heads=32,
        n_kv_heads=8,
        head_dim=128,
        d_ff=14336,
        vocab_size=128256,
        notes="Dense GQA (4:1 ratio), SwiGLU, RoPE theta=500k; fits easily in Colab T4/L4 or Mac.",
    ),
    "qwen25_32b": ModelSpec(
        name="Qwen2.5-32B",
        n_layers=64,
        d_model=5120,
        n_heads=40,
        n_kv_heads=8,
        head_dim=128,
        d_ff=27648,
        vocab_size=152064,
        notes="Sweet-spot model for single RTX PRO 6000 96GB (BF16 ~65GB, FP8 ~33GB with huge KV cache headroom).",
    ),
    "llama3_70b": ModelSpec(
        name="Llama-3-70B",
        n_layers=80,
        d_model=8192,
        n_heads=64,
        n_kv_heads=8,
        head_dim=128,
        d_ff=28672,
        vocab_size=128256,
        notes="Dense GQA (8:1 ratio); BF16 (~141GB) exceeds 96GB, while FP8 (~70.6GB) or W4A16 (~35.3GB) fits on a single RTX PRO 6000 96GB!",
    ),
    "deepseek_v3": ModelSpec(
        name="DeepSeek-V3 (671B / 37B Active)",
        n_layers=61,
        d_model=7168,
        n_heads=128,
        n_kv_heads=128,
        head_dim=128,
        d_ff=18432,
        vocab_size=129280,
        is_moe=True,
        n_dense_layers=3,
        n_routed_experts=256,
        top_k_experts=8,
        n_shared_experts=1,
        moe_d_ff=2048,
        use_mla=True,
        q_lora_rank=1536,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        notes="Fine-grained MoE (256 routed + 1 shared, top-8) + MLA (kv_lora_rank=512 + rope=64 -> 576 elems/layer/tok).",
    ),
}


def get_gpu_spec(key: str) -> GPUSpec:
    """按别名获取 GPU 规格."""
    k = key.lower().strip()
    if k not in GPU_SPECS:
        raise KeyError(f"Unknown GPU '{key}'. Available: {list(GPU_SPECS.keys())}")
    return GPU_SPECS[k]


def get_model_spec(key: str) -> ModelSpec:
    """按别名获取模型规格."""
    k = key.lower().strip()
    if k not in MODEL_SPECS:
        raise KeyError(f"Unknown model '{key}'. Available: {list(MODEL_SPECS.keys())}")
    return MODEL_SPECS[k]
