# backend/services/gradcam.py
"""
GRAD-CAM: Gradient-weighted Class Activation Mapping
======================================================
Paper: Selvaraju et al., 2017 — "Grad-CAM: Visual Explanations from
Deep Networks via Gradient-based Localization"

WHY THIS MATTERS CLINICALLY:
A model that says "Pneumonia: 0.87" is useful.
A model that says "Pneumonia: 0.87 — and here's the lower-right lung
lobe region that drove that prediction" is trustworthy.

Without explainability, a radiologist has no reason to trust the model.
With Grad-CAM, they can verify: "Yes, the model is looking at the right
anatomical region" — or catch: "The model is focusing on the image
watermark, not the lung — this prediction is spurious."

This is the difference between a tool and a black box.
"""

import torch
import numpy as np
import cv2
from pathlib import Path
from PIL import Image
import io
import base64
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent.parent / "ml"))
from train import ChestXRayClassifier

# ── Constants ─────────────────────────────────────────────────────────────────
_MODEL_DIR   = Path(__file__).resolve().parent.parent / "models" / "chest_xray"
_WEIGHTS_PATH = _MODEL_DIR / "model_weights_demo.pth"

LABELS = [
    "No Finding", "Atelectasis", "Cardiomegaly", "Effusion",
    "Infiltration", "Mass", "Nodule", "Pneumonia",
    "Pneumothorax", "Consolidation", "Edema", "Emphysema",
    "Fibrosis", "Pleural Thickening",
]

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ── Load PyTorch model once at module level ────────────────────────────────────
# WHY PyTorch here instead of ONNX?
# Grad-CAM needs gradients. Gradients require a backward pass.
# ONNX Runtime is inference-only — no backward pass, no Grad-CAM.
# So we keep a PyTorch model in memory specifically for explainability calls.
# This is the ONLY place PyTorch runs in production. Everything else uses ONNX.
print("Loading PyTorch model for Grad-CAM...")
_pt_model = ChestXRayClassifier(num_classes=14)

if _WEIGHTS_PATH.exists():
    _pt_model.load_state_dict(
        torch.load(str(_WEIGHTS_PATH), map_location="cpu")
    )
    print(f"  Weights loaded from: {_WEIGHTS_PATH}")
else:
    print(f"  WARNING: No weights at {_WEIGHTS_PATH} — using random weights")

_pt_model.eval()

# ── Target layer selection ─────────────────────────────────────────────────────
# WHY this specific layer?
# DenseNet-121's architecture ends with a "denseblock" followed by a
# "norm" (BatchNorm). The last denseblock is `features.denseblock4`.
# This layer has the richest semantic representation while still preserving
# spatial structure (7×7 feature maps for 224×224 input).
#
# DenseNet structure:
#   features.conv0          ← early edges/textures
#   features.denseblock1    ← low-level patterns
#   features.denseblock2    ← mid-level structures
#   features.denseblock3    ← organ shapes
#   features.denseblock4    ← ← ← THIS ONE: highest semantic content
#   features.norm5          ← normalization (no spatial info added)
#   classifier              ← linear layers (no spatial info)
_target_layers = [_pt_model.model.features.denseblock4]


def _preprocess_for_gradcam(image_bytes: bytes) -> tuple[torch.Tensor, np.ndarray]:
    """
    Returns both the normalized tensor (for model input) and the
    original RGB float array (for overlay rendering).
    
    WHY two outputs? 
    - The tensor goes INTO the model (normalized, CHW format)
    - The RGB array is the BACKGROUND of the heatmap overlay
      It must be [0,1] float, HWC format, NOT normalized
      (we want the overlay on the human-readable image, not the
       mean-subtracted version which looks washed out)
    """
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image = image.resize((224, 224), Image.LANCZOS)

    # RGB float for overlay — values in [0.0, 1.0], HWC
    rgb_float = np.array(image, dtype=np.float32) / 255.0

    # Normalized tensor for model input — CHW, batch dim added
    tensor = (rgb_float - IMAGENET_MEAN) / IMAGENET_STD
    tensor = tensor.transpose(2, 0, 1)                    # HWC → CHW
    tensor = torch.from_numpy(tensor).unsqueeze(0)        # [1, 3, 224, 224]

    return tensor, rgb_float


def generate_gradcam(
    image_bytes: bytes,
    target_class_idx: int | None = None,
) -> dict:
    """
    Generate a Grad-CAM heatmap for the given image.

    Args:
        image_bytes:       Raw bytes of the uploaded image.
        target_class_idx:  Which class to explain. If None, uses the
                           class with the highest predicted probability
                           (the model's own top choice).

    Returns:
        dict with:
          - heatmap_b64:     Base64-encoded PNG of the heatmap overlay
          - target_class:    Name of the explained class
          - target_class_idx: Index of the explained class
          - probabilities:   All 14 class probabilities
    """
    input_tensor, rgb_float = _preprocess_for_gradcam(image_bytes)

    # ── Forward pass to get predictions ───────────────────────────────────────
    with torch.no_grad():
        output = _pt_model(input_tensor)          # [1, 14]
        probs  = output[0].numpy()                # [14]

    # If no target specified, use the top predicted class
    if target_class_idx is None:
        target_class_idx = int(np.argmax(probs))

    target_class_name = LABELS[target_class_idx]

    # ── Grad-CAM computation ───────────────────────────────────────────────────
    # GradCAM context manager:
    # 1. Registers forward hooks on _target_layers to capture feature maps
    # 2. Registers backward hooks to capture gradients
    # 3. On __exit__, removes all hooks (no memory leaks)
    #
    # ClassifierOutputTarget tells Grad-CAM which class score to backprop from.
    # Without this, it would backprop from all outputs simultaneously,
    # producing a blended heatmap that doesn't correspond to any single disease.
    with GradCAM(model=_pt_model, target_layers=_target_layers) as cam:
        targets = [ClassifierOutputTarget(target_class_idx)]

        # cam() does the full forward+backward pass internally
        # Returns grayscale_cam: shape [1, 224, 224], values in [0, 1]
        grayscale_cam = cam(input_tensor=input_tensor, targets=targets)
        grayscale_cam = grayscale_cam[0]   # Remove batch dim → [224, 224]

    # ── Overlay heatmap on original image ─────────────────────────────────────
    # show_cam_on_image blends the heatmap (jet colormap) with the original.
    # use_rgb=True because our rgb_float is RGB order (PIL default),
    # not BGR (OpenCV default). Getting this wrong gives blue/red swap.
    cam_image = show_cam_on_image(
        rgb_float,
        grayscale_cam,
        use_rgb=True,
        colormap=cv2.COLORMAP_JET,   # Red = high attention, blue = low
        image_weight=0.5,            # 50% original image, 50% heatmap
    )
    # cam_image is uint8 [0,255], shape [224, 224, 3]

    # ── Encode to base64 PNG for HTTP response ─────────────────────────────────
    # WHY base64? The heatmap is image data. We could return a file URL,
    # but base64 embeds the image directly in the JSON response —
    # the frontend can display it immediately with a <img src="data:..."> tag
    # without a second HTTP request.
    pil_cam = Image.fromarray(cam_image)
    buffer  = io.BytesIO()
    pil_cam.save(buffer, format="PNG")
    heatmap_b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")

    # Build probability dict
    predictions = {
        label: round(float(p), 4)
        for label, p in zip(LABELS, probs)
    }
    predictions_sorted = dict(
        sorted(predictions.items(), key=lambda x: x[1], reverse=True)
    )

    return {
        "heatmap_b64":      heatmap_b64,
        "heatmap_data_url": f"data:image/png;base64,{heatmap_b64}",
        "target_class":     target_class_name,
        "target_class_idx": target_class_idx,
        "probabilities":    predictions_sorted,
        "top_finding":      max(predictions, key=predictions.get),
    }