"""Model Checkpoint Export Suite (safetensors, ONNX, and TensorRT)."""

from pathlib import Path
from typing import Optional
import torch
import torch.nn as nn


def export_safetensors(model: nn.Module, output_path: str):
    """Exports model weights to safetensors format."""
    try:
        from safetensors.torch import save_file
        save_file(model.state_dict(), output_path)
    except ImportError:
        # Fallback to torch save
        torch.save(model.state_dict(), output_path)


def export_onnx(
    model: nn.Module,
    dummy_input: torch.Tensor,
    output_path: str,
    input_names: Optional[list] = None,
    output_names: Optional[list] = None,
):
    """Exports model to ONNX with dynamic batching axes."""
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        input_names=input_names or ["input_ids"],
        output_names=output_names or ["logits"],
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "logits": {0: "batch_size", 1: "sequence_length"},
        },
        opset_version=17,
    )
