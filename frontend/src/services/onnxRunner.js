// frontend/src/services/onnxRunner.js
/**
 * ONNX Runtime Web: Running AI in the Browser
 * ============================================
 * 
 * ONNX Runtime Web compiles the ONNX model to WebAssembly (WASM) or
 * uses WebGL for GPU acceleration — entirely in the browser.
 * 
 * Historical context: This was impossible until ~2019. WebAssembly
 * (2017) made near-native performance achievable in the browser.
 * Google's TensorFlow.js (2018) proved the concept. ONNX Runtime Web
 * (Microsoft, 2020) extended it to all ONNX models.
 * 
 * WHY WASM? JavaScript is single-threaded and not optimized for
 * numerical computation. WebAssembly runs at near-native C++ speed
 * and can use SIMD (Single Instruction, Multiple Data) instructions
 * to process multiple array elements in parallel.
 */

import * as ort from 'onnxruntime-web';

// ImageNet normalization values — must match the backend preprocessor exactly
const MEAN = [0.485, 0.456, 0.406];
const STD  = [0.229, 0.224, 0.225];

const LABELS = [
  "No Finding", "Atelectasis", "Cardiomegaly", "Effusion",
  "Infiltration", "Mass", "Nodule", "Pneumonia",
  "Pneumothorax", "Consolidation", "Edema", "Emphysema",
  "Fibrosis", "Pleural Thickening",
];

let session = null; // Singleton — load model once

/**
 * Loads the ONNX model into the browser's WASM runtime.
 * Called once when the app initializes, not on every prediction.
 */
export async function loadModel(modelUrl = '/models/chest_xray/model_fp16.onnx') {
  if (session) return session; // Already loaded

  console.log('Loading ONNX model...');
  
  // Configure execution: prefer WebGL (GPU), fallback to WASM (CPU)
  // WebGL can be 5-10x faster than WASM for matrix operations
  ort.env.wasm.wasmPaths = '/ort-wasm/'; // Serve WASM files from public dir
  
  session = await ort.InferenceSession.create(modelUrl, {
    executionProviders: ['webgl', 'wasm'],
    graphOptimizationLevel: 'all', // Apply all runtime optimizations
  });
  
  console.log(`✓ Model loaded. Inputs: ${session.inputNames}, Outputs: ${session.outputNames}`);
  return session;
}

/**
 * Preprocesses an HTMLImageElement or canvas into a Float32Array tensor.
 * This mirrors the Python preprocessor exactly.
 */
function preprocessImage(imageElement, targetSize = 224) {
  const canvas = document.createElement('canvas');
  canvas.width = targetSize;
  canvas.height = targetSize;
  
  const ctx = canvas.getContext('2d');
  ctx.drawImage(imageElement, 0, 0, targetSize, targetSize);
  
  // ImageData: flat Uint8Array [R,G,B,A, R,G,B,A, ...]
  const { data } = ctx.getImageData(0, 0, targetSize, targetSize);
  
  // Convert to CHW Float32 tensor with normalization
  // WHY CHW? Convolutional neural networks process images channel-first:
  // all Red values, then all Green, then all Blue.
  const pixels = targetSize * targetSize;
  const tensor = new Float32Array(3 * pixels);
  
  for (let i = 0; i < pixels; i++) {
    const r = data[i * 4 + 0] / 255.0;  // Red channel
    const g = data[i * 4 + 1] / 255.0;  // Green channel
    const b = data[i * 4 + 2] / 255.0;  // Blue channel
    
    // Normalize and store in CHW format
    tensor[0 * pixels + i] = (r - MEAN[0]) / STD[0]; // Channel 0 (R)
    tensor[1 * pixels + i] = (g - MEAN[1]) / STD[1]; // Channel 1 (G)
    tensor[2 * pixels + i] = (b - MEAN[2]) / STD[2]; // Channel 2 (B)
  }
  
  return tensor;
}

/**
 * Main inference function. Takes an image element, returns predictions.
 */
export async function runInference(imageElement) {
  const sess = await loadModel();
  
  // Preprocess
  const tensorData = preprocessImage(imageElement);
  
  // Create ONNX tensor — shape [1, 3, 224, 224]
  const inputTensor = new ort.Tensor('float32', tensorData, [1, 3, 224, 224]);
  
  // Run inference
  const startTime = performance.now();
  const outputs = await sess.run({ input_image: inputTensor });
  const inferenceTime = performance.now() - startTime;
  
  // Extract predictions
  const probs = Array.from(outputs.predictions.data);
  
  const predictions = LABELS.map((label, i) => ({
    label,
    probability: parseFloat(probs[i].toFixed(4)),
  })).sort((a, b) => b.probability - a.probability);
  
  console.log(`Inference time: ${inferenceTime.toFixed(1)}ms`);
  
  return {
    predictions,
    topFinding: predictions[0].label,
    inferenceTimeMs: inferenceTime,
    ranOn: 'browser', // Mark as edge inference
  };
}