#!/usr/bin/env python3
"""
360AutoVision - Vision Model Test Script
Tests SmolVLM2-500M, MiniCPM-V 4.6, and Cosmos-Reason2-2B for vehicle damage assessment.

Usage:
    1. Start a server first:
       llama-server -m ./models/SmolVLM2-500M-Video-Instruct-Q4_K_M.gguf \
         --mmproj ./models/mmproj-SmolVLM2-500M-Video-Instruct-f16.gguf \
         --host 0.0.0.0 --port 8080 -c 4096

    2. Run this script:
       python3 test_vlm_models.py
"""

import os
import requests
import base64
import json
import time
import sys
from pathlib import Path

# Configuration — use env vars or defaults relative to project root
PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = Path(os.environ.get("MODELS_DIR", PROJECT_ROOT / "models"))
SAMPLE_IMAGE = Path(os.environ.get("SAMPLE_IMAGE", PROJECT_ROOT / "samples" / "car_damage_6.jpg"))

# Model configurations
MODELS = {
    "smolvlm2-500m": {
        "name": "SmolVLM2-500M",
        "server_port": 8080,
        "text_gguf": "SmolVLM2-500M-Video-Instruct-Q4_K_M.gguf",
        "mmproj": "mmproj-SmolVLM2-500M-Video-Instruct-f16.gguf",
        "size_mb": 480,
        "speed": "Fastest",
    },
    "minicpm-v4.6": {
        "name": "MiniCPM-V 4.6",
        "server_port": 8081,
        "text_gguf": "MiniCPM-V-4_6-Q4_K_M.gguf",
        "mmproj": "mmproj-MiniCPM-V-4.6-F16.gguf",
        "size_mb": 1600,
        "speed": "Medium",
    },
    "cosmos-reason2": {
        "name": "Cosmos-Reason2-2B",
        "server_port": 8082,
        "text_gguf": "Cosmos-Reason2-2B-Q4_K_M.gguf",
        "mmproj": "mmproj-Cosmos-Reason2-2B-F16.gguf",
        "size_mb": 2000,
        "speed": "Slowest",
    },
}

# Damage assessment prompts
PROMPTS = {
    "quick": "Describe this vehicle damage in 2 sentences.",
    "detailed": "Analyze this vehicle image in detail. Identify: 1) Type of damage (dent, scratch, crack, etc.) 2) Location on vehicle 3) Severity (minor/moderate/severe) 4) Estimated repair type.",
    "structured": """Analyze this vehicle image and return JSON with:
{
    "damage_type": "dent|scratch|crack|broken|other",
    "location": "front|rear|side|roof|other",
    "severity": "minor|moderate|severe",
    "components": ["list of damaged parts"],
    "repair_estimate": "low|medium|high"
}""",
}


def encode_image(image_path: Path) -> str:
    """Encode image to base64."""
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def test_model(
    model_key: str, image_path: Path, prompt: str, max_tokens: int = 256
) -> dict:
    """Test a single model with an image and prompt."""
    model = MODELS[model_key]
    port = model["server_port"]
    url = f"http://localhost:{port}/v1/chat/completions"

    # Encode image
    start_time = time.time()
    base64_image = encode_image(image_path)
    encode_time = time.time() - start_time

    # Prepare request
    payload = {
        "model": model["name"],
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{base64_image}"
                        },
                    },
                ],
            }
        ],
        "max_tokens": max_tokens,
        "temperature": 0.3,
    }

    # Send request
    start_time = time.time()
    try:
        response = requests.post(url, json=payload, timeout=120)
        response.raise_for_status()
        result = response.json()
        api_time = time.time() - start_time

        return {
            "success": True,
            "model": model["name"],
            "response": result["choices"][0]["message"]["content"],
            "encode_time": encode_time,
            "api_time": api_time,
            "total_time": encode_time + api_time,
            "tokens_used": result.get("usage", {}).get("total_tokens", 0),
        }
    except requests.exceptions.ConnectionError:
        return {
            "success": False,
            "model": model["name"],
            "error": f"Server not running on port {port}. Start with: llama-server -m {MODELS_DIR / model['text_gguf']} --mmproj {MODELS_DIR / model['mmproj']} --host 0.0.0.0 --port {port} -c 4096",
            "encode_time": encode_time,
            "api_time": 0,
            "total_time": encode_time,
        }
    except Exception as e:
        return {
            "success": False,
            "model": model["name"],
            "error": str(e),
            "encode_time": encode_time,
            "api_time": time.time() - start_time,
            "total_time": time.time() - start_time,
        }


def run_benchmark(image_path: Path, models_to_test: list = None):
    """Run benchmark on all specified models."""
    if models_to_test is None:
        models_to_test = list(MODELS.keys())

    print("=" * 70)
    print("360AutoVision - Vision Model Benchmark")
    print("=" * 70)
    print(f"Image: {image_path}")
    print(f"Models: {', '.join(models_to_test)}")
    print("=" * 70)

    results = []

    for model_key in models_to_test:
        print(f"\n--- Testing {MODELS[model_key]['name']} ---")
        print(f"Size: {MODELS[model_key]['size_mb']}MB | Speed: {MODELS[model_key]['speed']}")

        result = test_model(model_key, image_path, PROMPTS["quick"])
        results.append(result)

        if result["success"]:
            print(f"  Response ({result['api_time']:.2f}s):")
            print(f"  {result['response'][:200]}...")
        else:
            print(f"  Error: {result['error'][:200]}")

    # Summary
    print("\n" + "=" * 70)
    print("BENCHMARK SUMMARY")
    print("=" * 70)
    print(f"{'Model':<20} {'Status':<10} {'Time':<10} {'Speed':<10}")
    print("-" * 70)

    for r in results:
        if r["success"]:
            print(f"{r['model']:<20} {'OK':<10} {r['total_time']:.2f}s{'':<5} {MODELS[list(MODELS.keys())[results.index(r)]]['speed']}")
        else:
            print(f"{r['model']:<20} {'FAIL':<10} {r['total_time']:.2f}s{'':<5} N/A")

    print("=" * 70)


def test_damage_assessment(image_path: Path, model_key: str = "smolvlm2-500m"):
    """Test damage assessment with structured prompt."""
    print(f"\n{'=' * 70}")
    print(f"Damage Assessment Test - {MODELS[model_key]['name']}")
    print("=" * 70)

    for prompt_name, prompt in PROMPTS.items():
        print(f"\n--- Prompt: {prompt_name} ---")
        result = test_model(model_key, image_path, prompt, max_tokens=512)

        if result["success"]:
            print(f"  Response ({result['api_time']:.2f}s):")
            print(result["response"])
        else:
            print(f"  Error: {result['error']}")

    print("=" * 70)


def main():
    """Main function."""
    import argparse

    parser = argparse.ArgumentParser(description="360AutoVision Vision Model Test")
    parser.add_argument(
        "--image",
        type=Path,
        default=SAMPLE_IMAGE,
        help="Path to test image",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(MODELS.keys()),
        default=list(MODELS.keys()),
        help="Models to test",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run full benchmark",
    )
    parser.add_argument(
        "--assessment",
        action="store_true",
        help="Run damage assessment test",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Quick test (one model, one prompt)",
    )

    args = parser.parse_args()

    if args.quick:
        # Quick test - SmolVLM2-500M only
        print("Quick Test - SmolVLM2-500M")
        result = test_model("smolvlm2-500m", args.image, PROMPTS["quick"])
        if result["success"]:
            print(f"Response: {result['response']}")
        else:
            print(f"Error: {result['error']}")
    elif args.assessment:
        # Damage assessment test
        test_damage_assessment(args.image, args.models[0])
    else:
        # Full benchmark
        run_benchmark(args.image, args.models)


if __name__ == "__main__":
    main()
