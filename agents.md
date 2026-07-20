# Vision Models for Car Damage Assessment — Experiments & Results

## Overview
Testing CPU-friendly vision models for vehicle damage assessment using llama.cpp.

## All Models Tested (8 Total)

### Models That Work

#### 1. SmolVLM2-500M (FASTEST)
- **Size**: 500M parameters
- **Files**: `SmolVLM2-500M-Video-Instruct-Q4_K_M.gguf` (290MB) + `mmproj-SmolVLM2-500M-Video-Instruct-f16.gguf` (191MB)
- **Total**: 480MB
- **Speed**: 1.1s real time, 414ms encoding
- **Quality**: Good - accurate damage detection
- **Best for**: High-volume batch processing (~3,200 images/hour)
- **Test Output**: "The vehicle is a Volkswagen Passat, damaged in a collision, with visible cracks on the front bumper and side."

#### 2. MiniCPM-V 4.6 (BEST ACCURACY)
- **Size**: 1.3B parameters
- **Files**: `MiniCPM-V-4_6-Q4_K_M.gguf` (505MB) + `mmproj-MiniCPM-V-4.6-F16.gguf` (1.1GB)
- **Total**: 1.6GB
- **Speed**: 10.4s real time, 916ms encoding
- **Quality**: Best - detailed, accurate, no hallucinations
- **Best for**: Detailed damage reports, insurance claims
- **Test Output**: "The vehicle shows significant front-end damage, particularly to the headlight and front bumper, indicating a likely impact event. The car also has visible dents and scratches on the side, suggesting it was involved in a collision."

#### 3. Cosmos-Reason2-2B (BEST REASONING)
- **Size**: 2B parameters
- **Files**: `Cosmos-Reason2-2B-Q4_K_M.gguf` (1.2GB) + `mmproj-Cosmos-Reason2-2B-F16.gguf` (782MB)
- **Total**: 2GB
- **Speed**: 15.3s real time, 9,070ms encoding
- **Quality**: Concise - brief but accurate descriptions
- **Best for**: Quick assessments, low-latency applications
- **Test Output**: "The front passenger door and hood of the silver Volkswagen suffer significant damage, with the hood exhibiting a noticeable dent and the door panel visibly crushed and partially detached."

#### 4. SmolVLM-256M (TINIEST)
- **Size**: 256M parameters
- **Files**: `SmolVLM-256M-Instruct-Q8_0.gguf` (167MB) + `mmproj-SmolVLM-256M-Instruct-Q8_0.gguf` (100MB)
- **Total**: 267MB
- **Speed**: Fastest (371ms encoding)
- **Quality**: Poor - MISSED DAMAGE COMPLETELY
- **Test Output**: "The car is in good condition, with no visible signs of damage or wear."
- **Issue**: Too small to detect damage accurately

#### 5. SmolVLM2-2.2B
- **Size**: 2.2B parameters
- **Files**: `SmolVLM2-2.2B-Instruct-Q4_K_M.gguf` (1.1GB) + `mmproj-SmolVLM2-2.2B-Instruct-f16.gguf` (872MB)
- **Total**: 2GB
- **Speed**: 1.4s encoding
- **Quality**: Good but hallucinated details
- **Test Output**: "The car's airbag is deployed, indicating that the car has been in a serious accident. The car's interior is also damaged..."
- **Issue**: Hallucinated airbag deployment and engine damage

### Models That Failed

#### 6. InternVL3-1B
- **Size**: 1.3B parameters
- **Files**: `InternVL3-1B-Instruct-Q8_0.gguf` (644MB) + `mmproj-InternVL3-1B-Instruct-F16.gguf` (592MB)
- **Total**: 1.2GB
- **Speed**: 5,840ms encoding
- **Quality**: FAILED - Garbage output
- **Test Output**: "and/ and/ and/and/ and/and/and/and/and/and/and/and/an/and/and/and/an/..."
- **Issue**: Model produced repetitive garbage, unusable

#### 7. Qwen3.5-2B
- **Size**: 2B parameters
- **Files**: `Qwen3.5-2B.Q4_K_M.gguf` (1.2GB) + `mmproj-Qwen3.5-2B-F16.gguf` (638MB)
- **Total**: 1.8GB
- **Speed**: 8,130ms encoding
- **Quality**: FAILED - Empty/broken output
- **Test Output**: Empty lines followed by non-responsive characters
- **Issue**: Model produced no meaningful output

#### 8. Qwen3VL-2B
- **Size**: 2B parameters
- **Files**: `Qwen3VL-2B-Instruct-Q4_K_M.gguf` (1.1GB) + `mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf` (445MB)
- **Total**: 1.5GB
- **Speed**: 7,403ms encoding
- **Quality**: Partial - Repetitive text loops
- **Test Output**: "The front bumper is crumpled and broken, and the front fender is bent and deformed. The front bumper is crumpled and broken..." (repeated many times)
- **Issue**: Model got stuck in repetitive loops

---

## Summary Table

| Model | Status | Encoding Time | Quality | Issue |
|-------|--------|---------------|---------|-------|
| **SmolVLM2-500M** | WORKS | 414ms | Good | — |
| **MiniCPM-V 4.6** | WORKS | 916ms | Best | — |
| **Cosmos-Reason2-2B** | WORKS | 9,070ms | Concise | — |
| SmolVLM-256M | WORKS | 371ms | Poor | MISSED DAMAGE |
| SmolVLM2-2.2B | WORKS | 1,371ms | Good | Hallucinated |
| InternVL3-1B | FAILED | 5,840ms | — | Garbage output |
| Qwen3.5-2B | FAILED | 8,130ms | — | Empty output |
| Qwen3VL-2B | PARTIAL | 7,403ms | Fair | Repetitive loops |

---

## Benchmark Results (3 Recommended Models)

```
Model               Real Time   CPU Time    Speed       Quality
SmolVLM2-500M       1.1s        5.3s        Fastest     Good
MiniCPM-V 4.6       10.4s       63s         Medium      Best
Cosmos-Reason2-2B   15.3s       106s        Slowest     Concise
```

## Key Findings

1. **SmolVLM2-500M is 9x faster than MiniCPM-V 4.6** — 1.1s vs 10.4s real time, perfect for batch processing
2. **MiniCPM-V 4.6 is 40% faster than Cosmos-Reason2-2B** — 10.4s vs 15.3s, much more detailed output
3. **All models run on CPU** — No GPU required
4. **Size doesn't equal quality** — SmolVLM-256M (smallest) missed damage completely
5. **Some models are broken** — InternVL3-1B and Qwen3.5-2B produce garbage output
6. **Hallucination risk** — SmolVLM2-2.2B invented details (airbag, engine damage)

---

## CPU vs GPU Benchmark

### Test Hardware

| Component | Model |
|-----------|-------|
| **GPU** | NVIDIA GeForce RTX 3090 (24GB VRAM) |
| **CPU** | Intel Core i7-14700F (20 cores / 28 threads) |
| **RAM** | 30GB DDR4 |

### How It Works

llama.cpp supports two modes:
- **CPU-only** (default): `llama-server` runs entirely on CPU
- **GPU-accelerated**: Add `-ngl 99` flag to offload all layers to GPU via CUDA

### CPU-Only Results

| Model | Size | Time | Tokens | tok/s |
|-------|------|------|--------|-------|
| **SmolVLM2-500M** | 480MB | 1.22s | 28 | 23.0 |
| **MiniCPM-V 4.6** | 1.6GB | 14.74s | 178 | 12.1 |
| **Cosmos-Reason2-2B** | 2GB | 20.21s | 67 | 3.3 |

### GPU-Accelerated Results (-ngl 99)

| Model | Size | Time | Tokens | tok/s |
|-------|------|------|--------|-------|
| **SmolVLM2-500M** | 480MB | 1.08s | 31 | 28.7 |
| **MiniCPM-V 4.6** | 1.6GB | 12.06s | 192 | 15.9 |
| **Cosmos-Reason2-2B** | 2GB | 16.35s | 32 | 2.0 |

### Key Findings

1. **GPU speedup is 1.25-1.31x for small models** — The RTX 3090's 24GB VRAM is overkill for 500M-2B parameter models
2. **SmolVLM2-500M is fastest on both CPU and GPU** — 1.08s GPU, 1.22s CPU
3. **MiniCPM-V 4.6 benefits most from GPU** — Saves 2.68s per request (14.74s -> 12.06s)
4. **For production**: Always use `-ngl 99` with GPU — free performance with no quality loss

---

## Bounding Box Experiment

### Goal
Make models output BOTH a damage summary AND bounding box coordinates for each damage area.

### Results

| Model | Damage Summary | Bounding Boxes | Verdict |
|-------|---------------|----------------|---------|
| **SmolVLM2-500M** | Loops same sentence endlessly | No boxes | Broken |
| **MiniCPM-V 4.6** | Accurate damage descriptions | Labels correct, coords approximate | **Best classifier** |
| **Cosmos-Reason2-2B** | All-caps placeholder | Same coords every image | Broken |

### Key Finding
Small VLMs (<=2B parameters) can **classify damage types** correctly but **cannot produce accurate pixel coordinates**. The bounding boxes are always approximate or hallucinated.

For precise bounding boxes, use a dedicated object detection model (GroundingDINO, YOLO) alongside the VLM for classification.

---

## Object Detection vs VLM

| Type | What It Does | Input | Output |
|------|-------------|-------|--------|
| **VLM** (MiniCPM-V, SmolVLM2) | Reads/generates text | Image | Text description |
| **Object Detection** (GroundingDINO, YOLO) | Finds objects in images | Image + text prompt | Pixel coordinates |

For a complete damage assessment pipeline, combine:
1. **VLM** for damage classification and description
2. **Object Detection** for precise bounding box localization

---

## Recommendations

| Use Case | Model | Why |
|----------|-------|-----|
| High volume batch | SmolVLM2-500M | ~1.1s/image |
| Detailed reports | MiniCPM-V 4.6 | Most accurate, detailed damage assessment |
| Quick triage | SmolVLM2-500M | Fast first pass |
| Low-latency API | SmolVLM2-500M | Only model under 2 seconds |
