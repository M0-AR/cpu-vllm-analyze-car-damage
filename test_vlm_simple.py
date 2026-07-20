#!/usr/bin/env python3
"""
360AutoVision - Simple Vision Model Test
Tests SmolVLM2-500M, MiniCPM-V 4.6, and Cosmos-Reason2-2B using llama-mtmd-cli
"""

import os
import subprocess
import time
from pathlib import Path

# Configuration — use env vars or defaults relative to project root
PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = Path(os.environ.get("MODELS_DIR", PROJECT_ROOT / "models"))
SAMPLE_IMAGE = Path(os.environ.get("SAMPLE_IMAGE", PROJECT_ROOT / "samples" / "car_damage_6.jpg"))

# Model configurations
MODELS = {
    "smolvlm2-500m": {
        "name": "SmolVLM2-500M",
        "text_gguf": "SmolVLM2-500M-Video-Instruct-Q4_K_M.gguf",
        "mmproj": "mmproj-SmolVLM2-500M-Video-Instruct-f16.gguf",
        "size_mb": 480,
    },
    "minicpm-v4.6": {
        "name": "MiniCPM-V 4.6",
        "text_gguf": "MiniCPM-V-4_6-Q4_K_M.gguf",
        "mmproj": "mmproj-MiniCPM-V-4.6-F16.gguf",
        "size_mb": 1600,
    },
    "cosmos-reason2": {
        "name": "Cosmos-Reason2-2B",
        "text_gguf": "Cosmos-Reason2-2B-Q4_K_M.gguf",
        "mmproj": "mmproj-Cosmos-Reason2-2B-F16.gguf",
        "size_mb": 2000,
    },
}


def test_model(model_key: str, image_path: Path, prompt: str, max_tokens: int = 256) -> dict:
    """Test a single model with llama-mtmd-cli"""
    model = MODELS[model_key]

    cmd = [
        "llama-mtmd-cli",
        "-m", str(MODELS_DIR / model["text_gguf"]),
        "--mmproj", str(MODELS_DIR / model["mmproj"]),
        "--image", str(image_path),
        "--no-jinja",
        "-c", "4096",
        "-n", str(max_tokens),
        "-p", prompt,
    ]

    print(f"\n--- Testing {model['name']} ({model['size_mb']}MB) ---")
    print(f"Running: {' '.join(cmd[:5])}...")

    start_time = time.time()
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=120,
        )
        elapsed = time.time() - start_time

        # Extract response (skip llama.cpp log lines)
        output_lines = result.stdout.split('\n')
        response_lines = [line for line in output_lines if not line.startswith('0.') and line.strip()]
        response = '\n'.join(response_lines).strip()

        return {
            "success": True,
            "model": model["name"],
            "response": response[:500],  # Limit response length
            "time": elapsed,
            "size_mb": model["size_mb"],
        }
    except subprocess.TimeoutExpired:
        return {
            "success": False,
            "model": model["name"],
            "error": "Timeout (120s)",
            "time": 120,
            "size_mb": model["size_mb"],
        }
    except Exception as e:
        return {
            "success": False,
            "model": model["name"],
            "error": str(e),
            "time": time.time() - start_time,
            "size_mb": model["size_mb"],
        }


def run_benchmark(image_path: Path, models_to_test: list = None):
    """Run benchmark on all specified models"""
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
        result = test_model(model_key, image_path, "Describe this vehicle damage in 2 sentences.")
        results.append(result)

        if result["success"]:
            print(f"  Response ({result['time']:.2f}s):")
            print(f"  {result['response'][:200]}...")
        else:
            print(f"  Error: {result['error']}")

    # Summary
    print("\n" + "=" * 70)
    print("BENCHMARK SUMMARY")
    print("=" * 70)
    print(f"{'Model':<20} {'Status':<10} {'Time':<10} {'Size':<10}")
    print("-" * 70)

    for r in results:
        status = "OK" if r["success"] else "FAIL"
        print(f"{r['model']:<20} {status:<10} {r['time']:.2f}s{'':<5} {r['size_mb']}MB")

    print("=" * 70)
    return results


def main():
    """Main function"""
    import argparse

    parser = argparse.ArgumentParser(description="360AutoVision Vision Model Test")
    parser.add_argument("--image", type=Path, default=SAMPLE_IMAGE, help="Path to test image")
    parser.add_argument("--models", nargs="+", choices=list(MODELS.keys()), default=list(MODELS.keys()), help="Models to test")
    parser.add_argument("--quick", action="store_true", help="Quick test (SmolVLM2-500M only)")

    args = parser.parse_args()

    if args.quick:
        print("Quick Test - SmolVLM2-500M")
        result = test_model("smolvlm2-500m", args.image, "Describe this vehicle damage in 2 sentences.")
        if result["success"]:
            print(f"\nResponse ({result['time']:.2f}s):")
            print(result["response"])
        else:
            print(f"\nError: {result['error']}")
    else:
        run_benchmark(args.image, args.models)


if __name__ == "__main__":
    main()
