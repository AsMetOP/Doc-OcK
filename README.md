<div align="center">

<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=700&size=40&pause=1000&color=00D4FF&center=true&vCenter=true&width=600&lines=Doc+OcK+%F0%9F%A6%91;Medical+AI+Platform;Next-Gen+Diagnostic+Engine" alt="Doc OcK" />

<br/>

> **Eight arms. One brain. Clinical-grade AI.**
> *A next-generation medical imaging diagnostic platform built for the edge.*

<br/>

[![Phase](https://img.shields.io/badge/Phase-1%20Complete-00D4FF?style=for-the-badge&logo=checkmarx&logoColor=white)](https://github.com/AsMetOP/Doc-OcK)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![ONNX](https://img.shields.io/badge/ONNX-005CED?style=for-the-badge&logo=onnx&logoColor=white)](https://onnx.ai/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-61DAFB?style=for-the-badge&logo=react&logoColor=black)](https://react.dev/)
[![Python](https://img.shields.io/badge/Python_3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org/)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

<br/>

```
╔══════════════════════════════════════════════════════════╗
║   "With four arms I was an surgeon. With eight, a god."  ║
║                    — Otto Octavius                        ║
╚══════════════════════════════════════════════════════════╝
```

</div>

---

## 🧠 What is Doc OcK?

Doc OcK is a **next-generation medical imaging AI platform** — a multi-model diagnostic pipeline inspired by the eight-armed architecture of its namesake. Each "arm" is a specialized AI model (chest X-ray, skin lesion, DICOM volumetrics, RAG tutor) orchestrated by a single central intelligence.

Unlike traditional medical AI stacks that run heavy PyTorch inference on expensive cloud GPUs 24/7, Doc OcK is built **edge-first**: models are exported to ONNX and run directly in the user's browser via ONNX Runtime Web. Zero cloud compute per inference. Zero latency from round-trips.

> **Inspiration:** The original stack that inspired Doc OcK used 8 PyTorch models on AWS EC2 + FastAPI + ChromaDB + React/Three.js. Doc OcK reimagines the same vision with dramatically lower cost, higher scalability, and clinical-grade standards.

---

## ✨ Core Upgrades Over Traditional Stacks

| Feature | Traditional Stack | Doc OcK |
|---|---|---|
| **Inference Location** | Server-side GPU | 🟢 Edge (browser WASM / mobile NPU) |
| **Model Format** | PyTorch `.pth` (2GB+) | 🟢 ONNX FP16 (~14MB) |
| **Image Format** | JPEG/PNG only | 🟢 DICOM `.dcm` + standard formats |
| **RAG Type** | Text-only | 🟢 Vision-Language (image + text) |
| **Explainability** | Black box | 🟢 Grad-CAM heatmaps |
| **3D Viewer** | Desktop-only | 🟢 Mobile-first GLB/Three.js |
| **Cost per inference** | $$$  | 🟢 ~$0 (runs on device) |

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                         FRONTEND LAYER                               │
│                                                                     │
│  ┌──────────────────┐  ┌────────────────────┐  ┌────────────────┐  │
│  │   React UI        │  │ ONNX Runtime Web   │  │ Three.js 3D    │  │
│  │ Image Upload +    │─▶│ In-Browser Edge    │  │ Anatomy Viewer │  │
│  │ Results Display   │  │ Inference (WASM)   │  │ (Phase 4)      │  │
│  └──────────────────┘  └────────────────────┘  └────────────────┘  │
│           │ (fallback only)                                          │
└───────────┼─────────────────────────────────────────────────────────┘
            ▼
┌─────────────────────────────────────────────────────────────────────┐
│                         BACKEND LAYER                                │
│                                                                     │
│  ┌──────────────────┐  ┌────────────────────┐  ┌────────────────┐  │
│  │   FastAPI         │─▶│ Image Preprocessor │─▶│ ONNX Runtime   │  │
│  │ REST Endpoints   │  │ Resize/Normalize/  │  │ (Server        │  │
│  │ /predict /upload  │  │ Tensor Convert     │  │  Fallback)     │  │
│  └──────────────────┘  └────────────────────┘  └────────────────┘  │
│           │                                                          │
└───────────┼─────────────────────────────────────────────────────────┘
            ▼
┌─────────────────────────────────────────────────────────────────────┐
│                         AI / ML LAYER                                │
│                                                                     │
│  ┌──────────────────┐  ┌────────────────────┐  ┌────────────────┐  │
│  │  PyTorch Model   │─▶│   ONNX Export      │─▶│  .onnx File    │  │
│  │ DenseNet-121     │  │ FP16 / INT8        │  │ Served to      │  │
│  │ (Training only)  │  │ Quantized          │  │ Browser / API  │  │
│  └──────────────────┘  └────────────────────┘  └────────────────┘  │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
            ▼
┌─────────────────────────────────────────────────────────────────────┐
│                         STORAGE LAYER                                │
│                                                                     │
│  ┌──────────────────┐  ┌────────────────────┐  ┌────────────────┐  │
│  │  Model Registry  │  │   Result Store     │  │   ChromaDB     │  │
│  │ Versioned .onnx  │  │ Predictions +      │  │ Vector Store   │  │
│  │ files            │  │ Metadata           │  │ (Phase 4 RAG)  │  │
│  └──────────────────┘  └────────────────────┘  └────────────────┘  │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 🗺️ Phased Roadmap

```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  PHASE 1 ████████████████████████  ✅ COMPLETE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  Core FastAPI backend + React frontend
  DenseNet-121 chest X-ray classifier
  PyTorch → ONNX FP16 export pipeline (29MB → 14.5MB)
  Edge inference via ONNX Runtime Web (browser-side)
  14-class pathology prediction (NIH ChestX-ray14 schema)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  PHASE 2 ░░░░░░░░░░░░░░░░░░░░░░░░  🔄 IN PROGRESS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  Grad-CAM explainability heatmaps
  Visual highlighting of model focal regions
  XAI overlay on scan images

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  PHASE 3 ░░░░░░░░░░░░░░░░░░░░░░░░  📋 PLANNED
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  DICOM (.dcm) native file support via pydicom
  3D volumetric slice extraction
  Patient metadata ingestion pipeline

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  PHASE 4 ░░░░░░░░░░░░░░░░░░░░░░░░  📋 PLANNED
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  Vision-Language RAG tutor (ChromaDB + Mistral)
  Multimodal: image + text chunk retrieval
  Mobile-first 3D anatomy viewer (Three.js GLTFLoader)
  React Native cross-platform port
```

---

## 🧬 The ML Pipeline

```
Raw Image (JPEG / PNG / WebP / DICOM)
        │
        ▼
┌───────────────────────────────┐
│       Preprocessor            │
│  • Resize to 224×224          │
│  • Scale [0,255] → [0.0,1.0]  │
│  • Normalize (ImageNet μ/σ)   │
│  • HWC → CHW layout           │
│  • Add batch dim [1,3,224,224]│
└───────────────┬───────────────┘
                │
                ▼
┌───────────────────────────────┐
│    DenseNet-121 (ONNX FP16)   │
│                               │
│  ImageNet pretrained backbone │
│  + Custom classifier head:    │
│    Linear(1024→512)           │
│    ReLU + Dropout(0.3)        │
│    Linear(512→14)             │
│    Sigmoid (multi-label)      │
└───────────────┬───────────────┘
                │
                ▼
┌───────────────────────────────┐
│   14-Class Output Tensor      │
│   [batch, 14] probabilities   │
│                               │
│   No Finding, Atelectasis,    │
│   Cardiomegaly, Effusion,     │
│   Infiltration, Mass,         │
│   Nodule, Pneumonia,          │
│   Pneumothorax, Consolidation,│
│   Edema, Emphysema,           │
│   Fibrosis, Pleural Thickening│
└───────────────────────────────┘
```

> **Why Sigmoid, not Softmax?** Softmax forces probabilities to sum to 1, implying diseases are mutually exclusive. In real patients, co-morbidities are the norm. Sigmoid treats each class independently — a patient can simultaneously have Pneumonia AND Effusion AND Atelectasis.

> **Why DenseNet-121?** Used in the original CheXNet paper (Stanford, 2017) — the first model to match radiologist-level accuracy on chest X-rays. Dense connections solve the vanishing gradient problem: every layer receives gradients from all subsequent layers simultaneously.

---

## 📦 ONNX Export Pipeline

```
PyTorch .pth (trained weights)
        │
        ▼  torch.onnx.export(dynamo=False)
┌───────────────────────────────┐
│   Raw ONNX Graph              │
│   opset 18                    │
│   373 nodes                   │
│   ~29 MB FP32                 │
└───────────────┬───────────────┘
                │
                ▼  onnxsim.simplify()
┌───────────────────────────────┐
│   Simplified ONNX Graph       │
│   371 nodes (redundant ops    │
│   removed)                    │
│   ~29 MB FP32                 │
└───────────────┬───────────────┘
                │
                ▼  onnxconverter_common.float16
┌───────────────────────────────┐
│   FP16 Quantized Model        │
│   model_fp16.onnx             │
│   ~14.5 MB  ← 50% reduction  │
│   keep_io_types=True          │
│   (inputs/outputs stay FP32)  │
└───────────────────────────────┘
        │                  │
        ▼                  ▼
  Browser (WASM)     Server Fallback
  ONNX Runtime Web   onnxruntime
```

---

## 🗂️ Project Structure

```
doc-ock/
│
├── 📁 backend/
│   ├── main.py                      # FastAPI entry point + CORS
│   ├── 📁 routers/
│   │   └── imaging.py               # POST /api/v1/imaging/predict
│   ├── 📁 services/
│   │   ├── preprocessor.py          # Image normalization pipeline
│   │   └── onnx_inference.py        # Server-side ONNX runner
│   ├── 📁 models/
│   │   └── 📁 chest_xray/
│   │       ├── model.onnx           # FP32 simplified (29MB)
│   │       ├── model_fp16.onnx      # FP16 quantized (14.5MB)
│   │       ├── model_weights_demo.pth  # Weight snapshot for validation
│   │       └── labels.json          # 14 NIH ChestX-ray14 pathology classes
│   └── requirements.txt
│
├── 📁 ml/
│   ├── train.py                     # PyTorch model definition + training
│   ├── export_onnx.py               # PyTorch → ONNX conversion pipeline
│   ├── quantize.py                  # INT8/FP16 post-training quantization
│   └── validate_onnx.py             # Output parity check (PT vs ONNX)
│
├── 📁 frontend/
│   ├── 📁 src/
│   │   ├── App.jsx
│   │   ├── 📁 components/
│   │   │   ├── ImageUploader.jsx
│   │   │   └── DiagnosticResult.jsx
│   │   └── 📁 services/
│   │       └── onnxRunner.js        # In-browser ONNX Runtime Web runner
│   └── package.json
│
├── docker-compose.yml
├── .gitignore
└── README.md
```

---

## ⚡ Quickstart

### Prerequisites

```bash
Python 3.13+    Node.js 18+    Git
```

### 1. Clone

```bash
git clone https://github.com/AsMetOP/Doc-OcK.git
cd Doc-OcK
```

### 2. Backend Setup

```bash
cd backend
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate

pip install fastapi uvicorn onnxruntime Pillow numpy python-multipart
```

### 3. ML Setup & Export

```bash
# Install ML dependencies (dev only — not needed in production)
pip install torch torchvision onnx onnxsim onnxconverter-common

# Export the model (always run from repo root)
cd ..
python ml/export_onnx.py

# Validate ONNX matches PyTorch output
python ml/validate_onnx.py
# Expected: Max absolute difference < 0.0001 ✓
```

### 4. Run the Server

```bash
cd backend
uvicorn main:app --reload --port 8000
```

### 5. Test the API

Visit **`http://localhost:8000/docs`** for the interactive Swagger UI.

Or test directly with curl:

```bash
curl -X POST "http://localhost:8000/api/v1/imaging/predict" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@your_xray.jpg"
```

**Example Response:**

```json
{
  "predictions": {
    "No Finding": 0.8421,
    "Atelectasis": 0.0312,
    "Pneumonia": 0.0187,
    "Cardiomegaly": 0.0143
  },
  "top_finding": "No Finding",
  "model_version": "densenet121_fp16_v1"
}
```

---

## 🔬 API Reference

### `POST /api/v1/imaging/predict`

Runs server-side ONNX inference on an uploaded image. This is the fallback endpoint — primary inference runs browser-side via ONNX Runtime Web.

| Parameter | Type | Required | Description |
|---|---|---|---|
| `file` | `multipart/form-data` | ✅ | JPEG, PNG, or WebP image. Max 10MB. |

**Response Schema:**

```typescript
{
  predictions: Record<string, number>,  // 14 pathologies → [0.0, 1.0]
  top_finding: string,                   // Highest probability class
  model_version: string                  // Model identifier for audit trail
}
```

### `GET /health`

```json
{ "status": "ok", "phase": 1 }
```

---

## 🛠️ Tech Stack

<div align="center">

| Layer | Technology | Purpose |
|---|---|---|
| **Training** | PyTorch + torchvision | DenseNet-121 fine-tuning |
| **Export** | torch.onnx + onnxsim | Graph tracing + simplification |
| **Quantization** | onnxconverter-common | FP32 → FP16 weight conversion |
| **Edge Runtime** | ONNX Runtime Web | In-browser WASM inference |
| **Backend** | FastAPI + uvicorn | REST API + server fallback |
| **Preprocessing** | Pillow + NumPy | ImageNet normalization pipeline |
| **Clinical Data** | pydicom *(Phase 3)* | DICOM file parsing |
| **Vector DB** | ChromaDB *(Phase 4)* | RAG knowledge retrieval |
| **LLM** | Mistral AI *(Phase 4)* | Vision-Language tutoring |
| **Frontend** | React + Three.js | UI + 3D anatomy viewer |
| **Mobile** | React Native *(Phase 4)* | Cross-platform deployment |

</div>

---

## 🧪 Model Details

| Property | Value |
|---|---|
| Architecture | DenseNet-121 |
| Pretrained on | ImageNet |
| Fine-tuned for | NIH ChestX-ray14 (14 pathologies) |
| Input shape | `[1, 3, 224, 224]` (batch, RGB, H, W) |
| Output shape | `[1, 14]` (Sigmoid probabilities) |
| FP32 model size | 28.98 MB |
| FP16 model size | 14.5 MB |
| ONNX nodes | 371 (simplified from 373) |
| ONNX opset | 18 |
| Activation | Sigmoid (multi-label, not Softmax) |

---

## 🧩 Key Design Decisions

**Edge-first inference over server-side GPUs**
Running ONNX Runtime Web in the browser means each user's device handles its own inference. As user count scales from 1 to 1,000,000, your server bill stays flat. The model is fetched once and cached.

**`dynamo=False` on ONNX export**
PyTorch 2.x introduced a new Dynamo-based exporter. While more powerful, it decomposes BatchNorm and other operations differently, causing ~0.16 numerical divergence from the original PyTorch model. The legacy TorchScript exporter (`dynamo=False`) keeps divergence below `1e-4` — essential for medical applications where output parity is a clinical requirement.

**Sigmoid over Softmax**
Medical co-morbidities are common. A Softmax head would force the model to pick one disease over another. Sigmoid lets each pathology be independently scored — a patient can genuinely have Pneumonia *and* Effusion *and* Atelectasis simultaneously.

**FP16 `keep_io_types=True`**
The model weights are stored in FP16 for memory efficiency, but the input and output tensors remain FP32. This ensures compatibility with standard image data pipelines (which produce FP32 tensors) while still getting the 50% size reduction on parameters.

---

## 🚧 Roadmap

- [x] Phase 1 — Core pipeline, ONNX export, FastAPI backend
- [x] Phase 2 — Grad-CAM explainability heatmaps
- [ ] Phase 3 — DICOM native support, 3D volumetrics
- [ ] Phase 4 — Vision-Language RAG tutor, mobile 3D viewer
- [ ] Phase 5 — Multi-model routing (skin lesion, retinal, brain MRI)
- [ ] Phase 6 — Clinical audit trail, HIPAA-compliant data handling

---

## ⚠️ Disclaimer

Doc OcK is a **research and educational project**. It is not a certified medical device and must not be used for clinical diagnosis or patient care decisions. All predictions are for demonstration purposes only.

---

## 👨‍💻 Author

<div align="center">

**AsMetOP**

[![GitHub](https://img.shields.io/badge/GitHub-AsMetOP-181717?style=for-the-badge&logo=github)](https://github.com/AsMetOP)

*Building the eight arms, one phase at a time.*

---

<sub>Made with obsession, caffeine, and an unhealthy respect for Otto Octavius.</sub>

</div>
