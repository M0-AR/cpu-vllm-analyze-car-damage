# CPU-VLM Analyze Car Damage

> **CPU-friendly Vision-Language Models for vehicle damage assessment** — runs entirely on CPU, no GPU required.

Upload a car image and get instant damage analysis from three VLMs running locally via [llama.cpp](https://github.com/ggerganov/llama.cpp). Includes a Gradio web UI, CLI tools, and HTTP API integration.

<a href="https://github.com/M0-AR/cpu-vllm-analyze-car-damage/raw/main/readme_media/demo.webm">
  <img src="readme_media/demo.gif" alt="Demo" width="700">
</a>

---

## Why?

| Feature | Value |
|---------|-------|
| **No GPU required** | All models run on CPU |
| **Small models** | 500MB–2GB total per model |
| **Fast** | SmolVLM2-500M: ~1.2s/image on CPU |
| **Open source** | All code, scripts, and model configs included |
| **Structured output** | JSON damage reports ready for pipelines |

---

## Models Tested

8 models were benchmarked. **3 work reliably** for car damage assessment:

| Model | Size | Speed (CPU) | Quality | Use Case |
|-------|------|-------------|---------|----------|
| **SmolVLM2-500M** | 480MB | **~1.2s** | Good | Batch processing, real-time API |
| **MiniCPM-V 4.6** | 1.6GB | ~14.7s | **Best** | Detailed damage reports, insurance claims |
| **Cosmos-Reason2-2B** | 2GB | ~20.2s | Concise | Quick triage, reasoning tasks |

### Models That Failed

| Model | Issue |
|-------|-------|
| SmolVLM-256M | Missed damage completely |
| SmolVLM2-2.2B | Hallucinated details (airbag, engine) |
| InternVL3-1B | Garbage output (`and/and/and/...`) |
| Qwen3.5-2B | Empty output |
| Qwen3VL-2B | Repetitive text loops |

---

## Screenshots

**SmolVLM2-500M** — Fastest (~1.2s)
![SmolVLM2-500M](readme_media/01_SmolVLM2-500M.png)

**MiniCPM-V 4.6** — Best accuracy (~14.7s)
![MiniCPM-V 4.6](readme_media/02_MiniCPM-V-4.6.png)

**Cosmos-Reason2-2B** — Best reasoning (~20.2s)
![Cosmos-Reason2-2B](readme_media/03_Cosmos-Reason2-2B.png)

---

## Quick Start

### Prerequisites

- [llama.cpp](https://github.com/ggerganov/llama.cpp) (with `llama-server` and `llama-mtmd-cli`)
- Python 3.10+
- GGUF model files (see [Downloading Models](#downloading-models))

### 1. Download Models

```bash
# Set your models directory (default: ./models)
export MODELS_DIR=./models
mkdir -p $MODELS_DIR

# Download from HuggingFace (example for SmolVLM2-500M)
# Text model
wget -O $MODELS_DIR/SmolVLM2-500M-Video-Instruct-Q4_K_M.gguf \
  "https://huggingface.co/lmstudio-community/SmolVLM2-500M-Video-Instruct-GGUF/resolve/main/SmolVLM2-500M-Video-Instruct-Q4_K_M.gguf"

# Multimodal projection
wget -O $MODELS_DIR/mmproj-SmolVLM2-500M-Video-Instruct-f16.gguf \
  "https://huggingface.co/lmstudio-community/SmolVLM2-500M-Video-Instruct-GGUF/resolve/main/mmproj-SmolVLM2-500M-Video-Instruct-f16.gguf"
```

Repeat for MiniCPM-V 4.6 and Cosmos-Reason2-2B (see `start_servers.sh` for full model filenames).

### 2. Start Servers

```bash
chmod +x start_servers.sh stop_servers.sh
./start_servers.sh
```

### 3. Launch Gradio App

```bash
pip install gradio requests Pillow
python vlm_app.py
```

Open **http://localhost:7860** in your browser.

### 4. Or Use CLI

```bash
# Quick test with SmolVLM2-500M
python test_vlm_models.py --quick --image samples/car_damage_6.jpg

# Benchmark all models
python test_vlm_models.py --benchmark

# Damage assessment with structured prompts
python test_vlm_models.py --assessment
```

---

## Usage

### Gradio Web UI (`vlm_app.py`)

```bash
python vlm_app.py
```

- Upload any car image
- Customize prompts per model
- View responses side-by-side in tabs
- Timing stats included

### HTTP API (`test_vlm_models.py`)

```bash
# Full benchmark
python test_vlm_models.py --benchmark --image samples/car_damage_6.jpg

# Specific models
python test_vlm_models.py --models smolvlm2-500m minicpm-v4.6

# Structured damage assessment
python test_vlm_models.py --assessment --image samples/car_damage_1.jpg
```

### CLI (`test_vlm_simple.py`)

Uses `llama-mtmd-cli` directly (no server needed):

```bash
python test_vlm_simple.py --quick --image samples/car_damage_6.jpg
```

### Bounding Box Experiment (`test_vlm_boundingbox.py`)

Tests damage localization across all three models with 10 test images:

```bash
python test_vlm_boundingbox.py
```

Output: annotated images in `output/`, logs in `logs/`.

---

## Benchmark Results

### CPU vs GPU (Intel i7-14700F / RTX 3090)

| Model | CPU (tok/s) | GPU (tok/s) | CPU Time | GPU Time | Speedup |
|-------|-------------|-------------|----------|----------|---------|
| **SmolVLM2-500M** | 23.0 | 28.7 | 1.22s | 1.08s | 1.25x |
| **MiniCPM-V 4.6** | 12.1 | 15.9 | 14.74s | 12.06s | 1.31x |
| **Cosmos-Reason2-2B** | 3.3 | 2.0* | 20.21s | 16.35s | — |

*\*Cosmos tok/s lower on GPU because it generated fewer tokens (32 vs 67). Wall-clock time confirms GPU is faster.*

### Throughput Estimates

| Model | Images/Hour (CPU) | Images/Hour (GPU) |
|-------|--------------------|--------------------|
| SmolVLM2-500M | ~2,950 | ~3,330 |
| MiniCPM-V 4.6 | ~247 | ~299 |
| Cosmos-Reason2-2B | ~177 | ~220 |

### Key Findings

1. **GPU speedup is modest (1.25–1.31x)** for these small models — the bottleneck is model size, not hardware
2. **SmolVLM2-500M is 9x faster** than MiniCPM-V 4.6 (1.2s vs 14.7s)
3. **MiniCPM-V 4.6 is the most accurate** — best for detailed damage reports
4. **Size doesn't equal quality** — SmolVLM-256M (smallest) missed damage completely
5. **Some models are broken** — InternVL3-1B, Qwen3.5-2B produce garbage output

---

## Configuration

### Environment Variables

```bash
# Models directory (default: ./models)
export MODELS_DIR=/path/to/models

# Samples directory (default: ./samples)
export SAMPLES_DIR=/path/to/samples

# Output directory (default: ./output)
export OUTPUT_DIR=/path/to/output
```

### Port Configuration

Default ports (configured in `start_servers.sh`):

| Model | Port |
|-------|------|
| SmolVLM2-500M | 8080 |
| MiniCPM-V 4.6 | 8081 |
| Cosmos-Reason2-2B | 8082 |
| Gradio UI | 7860 |

**Note:** If port 8080 is in use (e.g., by another service), edit `start_servers.sh` and `vlm_app.py` to use ports 8083–8085 instead.

### GPU Acceleration

Add `-ngl 99` to offload all layers to GPU:

```bash
llama-server -m model.gguf --mmproj mmproj.gguf --port 8080 -ngl 99
```

Without `-ngl`, models run CPU-only (default behavior).

---

## Project Structure

```
cpu-vllm-analyze-car-damage/
├── vlm_app.py                  # Gradio web UI
├── test_vlm_models.py          # HTTP API benchmark
├── test_vlm_simple.py          # CLI benchmark (llama-mtmd-cli)
├── test_vlm_boundingbox.py     # Bounding box experiment
├── start_servers.sh            # Start all VLM servers
├── stop_servers.sh             # Stop all VLM servers
├── samples/                    # Test images
│   ├── car_damage_1.jpg
│   ├── car_damage_2.jpg
│   └── ...
├── readme_media/                # Screenshots and demo video
│   ├── 01_SmolVLM2-500M.png
│   ├── 02_MiniCPM-V-4.6.png
│   ├── 03_Cosmos-Reason2-2B.png
│   ├── demo.webm                # Full video demo
│   └── demo.gif                 # Animated preview for README
├── models/                     # GGUF model files (not in repo)
├── output/                     # Experiment outputs
├── logs/                       # Experiment logs
└── agents.md                   # Full experiment documentation
```

---

## Structured JSON Output

SmolVLM2-500M can output structured JSON for pipeline integration:

```json
{
  "severity": "low",
  "damage_areas": [
    {"type": "scratched", "area": "front"},
    {"type": "punctured", "area": "front"},
    {"type": "broke", "area": "front"}
  ],
  "estimated_cost_usd": 1000,
  "description": "A damaged Volkswagen Passat has been hit by a car..."
}
```

Response time: ~1.6s on GPU.

---

## Hardware Tested

| Component | Model |
|-----------|-------|
| GPU | NVIDIA GeForce RTX 3090 (24GB VRAM) |
| CPU | Intel Core i7-14700F (20 cores / 28 threads) |
| RAM | 30GB DDR4 |
| CUDA | 13.2 |

All models also run on CPU-only systems with no GPU.

---

## License

MIT License — see [LICENSE](LICENSE).

---

## Acknowledgments

- [llama.cpp](https://github.com/ggerganov/llama.cpp) — CPU/GPU inference engine
- [SmolVLM2](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct) — HuggingFace
- [MiniCPM-V](https://github.com/OpenBMB/MiniCPM-V) — OpenBMB
- [Cosmos-Reason2](https://huggingface.co/nvidia/Cosmos-Reason2-2B) — NVIDIA
