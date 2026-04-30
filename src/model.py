"""
Model loading utilities for Qwen2-VL in SDFT framework.
The same model weights serve as both teacher (demo-conditioned)
and student (query-only) — no separate model copy needed.
"""

import torch
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from typing import Optional


def load_model_and_processor(
    model_name: str = "Qwen/Qwen2-VL-2B-Instruct",
    torch_dtype: torch.dtype = torch.bfloat16,
    device_map: str = "auto",
    attn_implementation: Optional[str] = "flash_attention_2",
) -> tuple:
    """
    Load Qwen2-VL model and processor.

    Returns the same model used in both teacher and student roles.
    In SDFT, role is determined purely by input context (with/without demonstration),
    not by separate model weights.

    Args:
        model_name: HuggingFace model ID.
        torch_dtype: Dtype for model weights.
        device_map: Device placement strategy.
        attn_implementation: Attention backend. Falls back to eager if flash_attn unavailable.

    Returns:
        (model, processor) tuple.
    """
    try:
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            device_map=device_map,
            attn_implementation=attn_implementation,
        )
    except Exception:
        # Fallback if flash_attention_2 not available
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            device_map=device_map,
        )

    processor = AutoProcessor.from_pretrained(model_name)

    return model, processor


def get_model_device(model: Qwen2VLForConditionalGeneration) -> torch.device:
    return next(model.parameters()).device
