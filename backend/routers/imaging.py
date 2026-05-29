# backend/routers/imaging.py
import json
import numpy as np
from pathlib import Path
from fastapi import APIRouter, File, UploadFile, HTTPException
from PIL import Image
import io
import onnxruntime as ort
from services.gradcam import generate_gradcam, LABELS as GRADCAM_LABELS

router = APIRouter()

# Load model ONCE at module level — NOT per request.
# WHY? Loading a 16MB file from disk on every request adds 100-500ms latency.
# Module-level loading means it happens once at server startup.
MODEL_PATH = Path(__file__).parent.parent / "models" / "chest_xray" / "model.onnx"
LABELS_PATH = Path(__file__).parent.parent / "models" / "chest_xray" / "labels.json"
MODEL_PATH = Path(__file__).parent.parent / "models" / "chest_xray" / "model.onnx"

# Guard: fail loudly and clearly if the model file is missing or empty
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found at {MODEL_PATH}. "
        "Run ml/export_onnx.py first to generate the ONNX file."
    )
if MODEL_PATH.stat().st_size < 1000:
    raise ValueError(
        f"Model file at {MODEL_PATH} appears empty ({MODEL_PATH.stat().st_size} bytes). "
        "The export likely failed — re-run ml/export_onnx.py."
    )

session = ort.InferenceSession(
    str(MODEL_PATH),
    providers=["CPUExecutionProvider"],  # CPU only
)

session = ort.InferenceSession(
    str(MODEL_PATH),
    # Execution providers: ONNX Runtime tries each in order
    # CUDAExecutionProvider: uses NVIDIA GPU (fastest)
    # CPUExecutionProvider: fallback to CPU (always available)
    providers=["CPUExecutionProvider"],
)

with open(LABELS_PATH) as f:
    LABELS = json.load(f)

# ImageNet normalization constants (used because DenseNet was pretrained on ImageNet)
# WHY these exact values? They're the mean and std of the ImageNet dataset's
# RGB channels. Normalizing with them ensures our input distribution matches
# what the network was trained on.
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """Convert raw image bytes to a normalized tensor for the model."""
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image = image.resize((224, 224), Image.LANCZOS)  # High-quality downsampling
    
    arr = np.array(image, dtype=np.float32) / 255.0   # Scale [0,255] → [0.0, 1.0]
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD         # Normalize
    arr = arr.transpose(2, 0, 1)                       # HWC → CHW (PyTorch convention)
    arr = arr[np.newaxis, ...]                         # Add batch dim: [1, 3, 224, 224]
    return arr


@router.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Server-side inference endpoint (fallback when browser ONNX fails).
    
    The primary inference path is browser-side (ONNX Runtime Web).
    This endpoint is the fallback for devices that can't run ONNX RT Web.
    """
    if file.content_type not in ("image/jpeg", "image/png", "image/webp"):
        raise HTTPException(status_code=400, detail="Only JPEG/PNG/WebP accepted")
    
    image_bytes = await file.read()
    if len(image_bytes) > 10 * 1024 * 1024:  # 10MB limit
        raise HTTPException(status_code=400, detail="File exceeds 10MB limit")

    try:
        tensor = preprocess_image(image_bytes)
        outputs = session.run(["predictions"], {"input_image": tensor})
        probabilities = outputs[0][0].tolist()  # Shape: [14] for 14 pathologies
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")

    # Build result dict: {label: probability}
    results = {label: round(float(prob), 4) for label, prob in zip(LABELS, probabilities)}
    # Sort by confidence, descending
    results_sorted = dict(sorted(results.items(), key=lambda x: x[1], reverse=True))

    return {
        "predictions": results_sorted,
        "top_finding": max(results, key=results.get),
        "model_version": "densenet121_fp16_v1",
    }

@router.post("/explain")
async def explain(
    file: UploadFile = File(...),
    target_class: str | None = None,   # Optional: "Pneumonia", "Effusion", etc.
):
    """
    Generate a Grad-CAM heatmap explaining the model's prediction.
    
    This is heavier than /predict (~300ms vs ~50ms) because it runs
    a full PyTorch forward+backward pass. Call it on-demand when the
    user requests an explanation, not on every upload.
    
    Optional target_class: if provided, explains that specific disease.
    If omitted, explains the model's top predicted class.
    """
    if file.content_type not in ("image/jpeg", "image/png", "image/webp"):
        raise HTTPException(status_code=400, detail="Only JPEG/PNG/WebP accepted")

    image_bytes = await file.read()
    if len(image_bytes) > 10 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File exceeds 10MB limit")

    # Resolve target class index
    target_idx = None
    if target_class:
        if target_class not in GRADCAM_LABELS:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown class '{target_class}'. Valid: {GRADCAM_LABELS}"
            )
        target_idx = GRADCAM_LABELS.index(target_class)

    try:
        result = generate_gradcam(image_bytes, target_class_idx=target_idx)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Grad-CAM error: {str(e)}")

    return {
        "heatmap_data_url": result["heatmap_data_url"],
        "target_class":     result["target_class"],
        "target_class_idx": result["target_class_idx"],
        "probabilities":    result["probabilities"],
        "top_finding":      result["top_finding"],
        "model_version":    "densenet121_gradcam_v1",
    }