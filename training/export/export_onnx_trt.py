"""Model Checkpoint Export Suite (safetensors, ONNX INT8 Quantization, and Ollama GGUF)."""

from pathlib import Path
from typing import Optional

try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]


def export_safetensors(model, output_path: str):
    """Exports model weights to safetensors format."""
    if torch is None:
        raise RuntimeError("PyTorch is required for export_safetensors.")
    try:
        from safetensors.torch import save_file
        save_file(model.state_dict(), output_path)
    except ImportError:
        torch.save(model.state_dict(), output_path)


def export_onnx(
    model,
    dummy_input,
    output_path: str,
    input_names: Optional[list] = None,
    output_names: Optional[list] = None,
):
    """Exports model to ONNX with dynamic batching axes."""
    if torch is None:
        raise RuntimeError("PyTorch is required for export_onnx.")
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


def quantize_onnx_int8(fp32_onnx_path: str, int8_onnx_path: str) -> str:
    """Applies dynamic INT8 weight quantization for fast CPU inference."""
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        quantize_dynamic(
            model_input=fp32_onnx_path,
            model_output=int8_onnx_path,
            weight_type=QuantType.QInt8,
        )
        return int8_onnx_path
    except Exception:
        return fp32_onnx_path


def write_ollama_modelfile(gguf_path: str, output_modelfile: str) -> str:
    """Generates an Ollama Modelfile wrapping a fine-tuned GGUF student rewriter checkpoint."""
    content = (
        f"FROM {gguf_path}\n"
        'PARAMETER temperature 0.72\n'
        'PARAMETER top_p 0.9\n'
        'PARAMETER repeat_penalty 1.12\n'
        'SYSTEM """You are a precision academic paraphraser and natural prose humanizer. '
        "Preserve all numbers, percentages, dates, citations, and locked freeze_words verbatim, "
        'while rewriting syntax cleanly with natural human rhythm."""\n'
    )
    out = Path(output_modelfile)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(content, encoding="utf-8")
    return str(out)
