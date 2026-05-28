# ml/validate_onnx.py
"""
WHY VALIDATE?
The export process involves numerical operations (dtype conversions, graph
optimizations). It's possible for a bug to introduce a small but dangerous
divergence between the PyTorch model and the ONNX model.

In medical AI, a divergence of even 0.01 on a probability score can change
a clinical recommendation. We must verify ONNX output ≈ PyTorch output.
"""

import torch
import numpy as np
import onnxruntime as ort
from pathlib import Path
import sys

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT   = _SCRIPT_DIR.parent
_MODEL_DIR   = _REPO_ROOT / "backend" / "models" / "chest_xray"

sys.path.append(str(_SCRIPT_DIR))
from train import ChestXRayClassifier


def validate(
    weights_path: str | None = None,
    onnx_path: str | None = None,
):
    weights_path = Path(weights_path) if weights_path else _MODEL_DIR / "model_weights_demo.pth"
    onnx_path    = Path(onnx_path)    if onnx_path    else _MODEL_DIR / "model.onnx"

    print(f"PyTorch weights: {weights_path}")
    print(f"ONNX model:      {onnx_path}")

    # ── Load PyTorch model with the SAME weights that were exported ────────────
    # WHY: ChestXRayClassifier() re-initializes random weights every call.
    # We must load the snapshot saved during export, otherwise we're comparing
    # two completely different random models against each other.
    if not weights_path.exists():
        print(f"\nERROR: weights snapshot not found at {weights_path}")
        print("Re-run export_onnx.py first — it now saves a weights snapshot.")
        return

    pt_model = ChestXRayClassifier(num_classes=14)
    pt_model.load_state_dict(torch.load(str(weights_path), map_location="cpu"))
    pt_model.eval()

    # ── Fixed test input — same seed = same tensor in both runs ───────────────
    torch.manual_seed(42)
    test_input = torch.randn(1, 3, 224, 224)

    # ── PyTorch forward pass ───────────────────────────────────────────────────
    with torch.no_grad():
        pt_output = pt_model(test_input).numpy()

    # ── ONNX Runtime forward pass ──────────────────────────────────────────────
    session = ort.InferenceSession(
        str(onnx_path),
        providers=["CPUExecutionProvider"],
    )
    ort_output = session.run(["predictions"], {"input_image": test_input.numpy()})[0]

    # ── Compare ────────────────────────────────────────────────────────────────
    max_diff  = float(np.max(np.abs(pt_output - ort_output)))
    mean_diff = float(np.mean(np.abs(pt_output - ort_output)))

    print(f"\nMax absolute difference:  {max_diff:.8f}")
    print(f"Mean absolute difference: {mean_diff:.8f}")

    # FP32 export threshold: 1e-5. If using FP16 model, use 1e-2.
    threshold = 1e-4
    if max_diff < threshold:
        print(f"\nVALIDATION PASSED — outputs match within {threshold}")
        print("The ONNX model is a faithful copy of the PyTorch model.")
    else:
        print(f"\nVALIDATION FAILED — difference {max_diff:.6f} exceeds {threshold}")
        print("Possible causes:")
        print("  1. Export ran with model.eval() skipped (unlikely with our script)")
        print("  2. weights_demo.pth is from a different export run than model.onnx")
        print("     → Re-run export_onnx.py to regenerate both files together")


if __name__ == "__main__":
    validate()