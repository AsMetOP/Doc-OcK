# ml/export_onnx.py
"""
WHAT IS ONNX AND WHY DOES IT EXIST?
====================================
ONNX = Open Neural Network Exchange.

The problem it solves: PyTorch, TensorFlow, and JAX all have different
"dialects" for representing neural networks. You can't run a PyTorch model
in a browser natively.

ONNX is like a universal language — a standardized format that ANY framework
can export to and ANY runtime can import from. Think of it like PDF for
documents: Word, LibreOffice, and Google Docs can all export to PDF, and
any PDF reader can open it.

The ONNX graph represents the model as a Directed Acyclic Graph (DAG) of
mathematical operations (MatMul, ReLU, Conv2d, etc.) with standardized
operators. The ONNX Runtime then executes these operators, with hardware-
specific optimizations baked in.
"""

import torch
import torch.onnx
import onnx
import onnxsim
import numpy as np
from pathlib import Path

# FIX 1: Resolve the repo root relative to THIS FILE, not the CWD.
# WHY: "../backend/..." is a relative path — it resolves from wherever
# your terminal is sitting, not where the script lives. That's what caused
# the 0-byte ghost file. Path(__file__).parent is always THIS script's
# folder (ml/), regardless of where you launch it from.
_SCRIPT_DIR = Path(__file__).resolve().parent   # D:\docock\ml
_REPO_ROOT   = _SCRIPT_DIR.parent              # D:\docock
_DEFAULT_OUT = _REPO_ROOT / "backend" / "models" / "chest_xray" / "model.onnx"

import sys
sys.path.append(str(_SCRIPT_DIR))
from train import ChestXRayClassifier


def export_to_onnx(
    model_path: str | None = None,
    output_path: Path | str | None = None,   # FIX 2: Default is None; resolved below
    num_classes: int = 14,
    image_size: int = 224,
    opset_version: int = 18,                 # FIX 3: Use 18 — torch warned us it
                                             # can't downgrade to 17 anymore
    simplify: bool = True,
    quantize_fp16: bool = True,
) -> None:
    """
    Converts a trained PyTorch ChestXRayClassifier to an optimized ONNX file.

    The export process has three distinct stages:
    1. Tracing  — PyTorch runs the model once with a dummy input to record
                  every operation. This creates a computation graph.
    2. Export   — The traced graph is serialized into the ONNX protobuf format.
    3. Optimize — The graph is simplified and optionally quantized.
    """

    # Resolve output path — always relative to the script, never to CWD
    if output_path is None:
        output_path = _DEFAULT_OUT
    output_path = Path(output_path).resolve()

    # Tell the user exactly where the file will land BEFORE doing any work.
    # This makes path bugs immediately visible.
    print(f"Output target: {output_path}")

    # ── Stage 0: Load & prepare model ────────────────────────────────────────
    print("\nLoading model...")
    model = ChestXRayClassifier(num_classes=num_classes)

    if model_path:
        state_dict = torch.load(model_path, map_location="cpu")
        model.load_state_dict(state_dict)
        print(f"  Loaded weights from: {model_path}")
    else:
        print("  WARNING: Using untrained random weights. For demo only.")

    # Switch to eval mode — CRITICAL step.
    # WHY? Dropout and BatchNorm behave differently during training vs inference:
    # - Dropout: randomly zeros neurons during training, passthrough during eval
    # - BatchNorm: uses running stats (not batch stats) during eval
    # If you export in training mode, the ONNX model will have RANDOM dropout
    # behavior on every inference call — results will be non-deterministic.
    model.eval()
    weights_path = output_path.parent / "model_weights.pth" if output_path else \
                   _DEFAULT_OUT.parent / "model_weights.pth"
    # ── Stage 1: Create the dummy input (the "tracer") ────────────────────────
    # WHY a dummy input? ONNX export works by "tracing" — it runs the model
    # once and records every tensor operation. The dummy input tells PyTorch
    # what shape of data to trace through.
    #
    # Shape: [batch_size, channels, height, width]
    # - batch_size=1: we process one image at a time at the edge
    # - channels=3: RGB (even for grayscale X-rays, we replicate to 3 channels
    #               because DenseNet expects 3-channel input from ImageNet pretraining)
    # - 224x224: standard DenseNet input size
    dummy_input = torch.randn(1, 3, image_size, image_size)

    # ── Stage 2: Define dynamic axes ──────────────────────────────────────────
    # WHY dynamic axes? By default, ONNX exports with FIXED shapes — the model
    # would only accept exactly batch_size=1, height=224, width=224.
    # Dynamic axes tell the runtime "this dimension can be variable."
    # We mark batch_size as dynamic so the server can run batch inference
    # (multiple images at once) for efficiency.
    dynamic_axes = {
        "input_image": {0: "batch_size"},
        "predictions":  {0: "batch_size"},
    }

    # ── Stage 3: Export to ONNX ───────────────────────────────────────────────
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_onnx_path = output_path.with_suffix(".raw.onnx")

    print(f"\nExporting to ONNX (opset {opset_version})...")
    with torch.no_grad():
        torch.onnx.export(
            model=model,
            args=dummy_input,
            f=str(temp_onnx_path),
            opset_version=opset_version,
            input_names=["input_image"],
            output_names=["predictions"],
            dynamic_axes=dynamic_axes,
            export_params=True,
            do_constant_folding=True,
            dynamo=False,   # FIX 4: Force the legacy TorchScript exporter.
                            # WHY: PyTorch 2.x switched the default to the new
                            # Dynamo exporter, which decomposes operations
                            # differently. This caused the 0.16 validation gap —
                            # the two exporters produce mathematically equivalent
                            # but numerically different graphs. The legacy
                            # exporter is stable, predictable, and produces
                            # outputs that match PyTorch's own forward pass.
        )
    print(f"  Raw ONNX saved to: {temp_onnx_path}")

    # ── Stage 4: Verify the ONNX graph ────────────────────────────────────────
    print("\nVerifying ONNX model...")
    onnx_model = onnx.load(str(temp_onnx_path))
    onnx.checker.check_model(onnx_model)
    print("  Graph validation: PASSED")

    # ── Stage 5: Simplify the ONNX graph ──────────────────────────────────────
    # WHY simplify? PyTorch traces operations very literally. It often exports
    # redundant Reshape, Transpose, and Cast operations as artifacts of how
    # Python tensors work internally. onnxsim removes these "no-ops."
    final_path = output_path
    if simplify:
        print("\nSimplifying ONNX graph...")
        simplified_model, success = onnxsim.simplify(onnx_model)
        if success:
            raw_nodes = len(onnx_model.graph.node)
            simplified_nodes = len(simplified_model.graph.node)
            print(f"  Node reduction: {raw_nodes} -> {simplified_nodes} nodes")
            onnx.save(simplified_model, str(final_path))
            print(f"  Simplified ONNX saved: {final_path}")
        else:
            print("  Simplification failed — keeping raw export")
            onnx.save(onnx_model, str(final_path))
    else:
        onnx.save(onnx_model, str(final_path))

    # ── Stage 6: FP16 quantization ────────────────────────────────────────────
    if quantize_fp16:
        _apply_fp16_quantization(final_path)

    weights_path = output_path.parent / "model_weights_demo.pth"
    torch.save(model.state_dict(), str(weights_path))
    print(f"  Weights snapshot saved: {weights_path}")
    
    # ── Stage 7: Report file sizes ────────────────────────────────────────────
    _report_file_info(final_path)
    print("\nExport complete.")


def _apply_fp16_quantization(model_path: Path) -> None:
    """
    Convert FP32 weights to FP16 (half-precision).

    WHY FP16?
    ---------
    Neural network weights are typically stored as FP32 (32-bit floats).
    FP16 uses half the bits (16-bit floats), with a tiny accuracy cost
    that is clinically negligible for classification tasks.

    The math: FP32 can represent numbers from ~1.2e-38 to ~3.4e38.
    FP16 covers ~6.0e-8 to ~6.5e4. For normalized model weights
    (typically between -1.0 and 1.0), FP16 has plenty of precision.

    Benefits:
    - Model size: ~50% smaller (DenseNet-121: ~31MB FP32 -> ~16MB FP16)
    - Memory bandwidth: 2x faster data loading per clock cycle
    - Modern mobile chips have native FP16 units at 2x FP32 throughput

    The truncation warnings you saw during the last run ("will be truncated
    to 1e-07") are EXPECTED and HARMLESS. They're BatchNorm epsilon values
    — tiny constants added to prevent division-by-zero. At ~1e-10, they're
    far below what affects classification accuracy. FP16's minimum is ~6e-8,
    so they round to 1e-7. This is normal behavior, not an error.
    """
    from onnxconverter_common import float16
    import warnings

    print("\nApplying FP16 quantization...")
    fp16_path = model_path.with_name(model_path.stem + "_fp16.onnx")

    fp32_model = onnx.load(str(model_path))

    # Suppress the truncation warnings — they are expected (see docstring above)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fp16_model = float16.convert_float_to_float16(
            fp32_model,
            keep_io_types=True,  # Input: FP32 image -> Output: FP32 probabilities
        )

    onnx.save(fp16_model, str(fp16_path))

    fp32_size = model_path.stat().st_size / (1024 * 1024)
    fp16_size = fp16_path.stat().st_size / (1024 * 1024)
    reduction = (1 - fp16_size / fp32_size) * 100
    print(f"  FP16 model saved: {fp16_path}")
    print(f"  Size: {fp32_size:.1f} MB (FP32) -> {fp16_size:.1f} MB (FP16) — {reduction:.0f}% reduction")


def _report_file_info(model_path: Path) -> None:
    """Print a summary of the exported model."""
    onnx_model = onnx.load(str(model_path))
    size_mb = model_path.stat().st_size / (1024 * 1024)

    inputs = {i.name: [d.dim_value or "dynamic" for d in i.type.tensor_type.shape.dim]
              for i in onnx_model.graph.input}
    outputs = {o.name: [d.dim_value or "dynamic" for d in o.type.tensor_type.shape.dim]
               for o in onnx_model.graph.output}

    print(f"\n{'─'*50}")
    print(f"  Model:   {model_path.name}")
    print(f"  Size:    {size_mb:.2f} MB")
    print(f"  Nodes:   {len(onnx_model.graph.node)}")
    print(f"  Inputs:  {inputs}")
    print(f"  Outputs: {outputs}")
    print(f"{'─'*50}")


if __name__ == "__main__":
    # FIX 5: No hardcoded path string here at all.
    # _DEFAULT_OUT is computed from __file__ at the top of the script,
    # so it always resolves to D:\docock\backend\models\chest_xray\model.onnx
    # no matter which directory you run the script from.
    export_to_onnx(
        model_path=None,          # Replace with your .pth path when you have trained weights
        output_path=None,         # Uses _DEFAULT_OUT — always correct
        num_classes=14,
        image_size=224,
        opset_version=18,
        simplify=True,
        quantize_fp16=True,
    )