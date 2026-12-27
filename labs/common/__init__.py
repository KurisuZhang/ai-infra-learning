"""Shared hardware specs, model presets, and CLI utilities for AI Infra Labs."""

from common.hardware_specs import (
    GPU_SPECS,
    MODEL_SPECS,
    GPUSpec,
    ModelSpec,
    get_gpu_spec,
    get_model_spec,
)
from common.utils import (
    format_bytes,
    format_flops,
    print_table,
    seed_everything,
    select_device,
)

__all__ = [
    "GPU_SPECS",
    "MODEL_SPECS",
    "GPUSpec",
    "ModelSpec",
    "get_gpu_spec",
    "get_model_spec",
    "format_bytes",
    "format_flops",
    "print_table",
    "seed_everything",
    "select_device",
]
