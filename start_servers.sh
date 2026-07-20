#!/bin/bash
# 360AutoVision - Start Vision Model Servers
# Starts all three models on different ports for testing
#
# Usage:
#   ./start_servers.sh              # Use defaults (ports 8080-8082)
#   ./start_servers.sh --gpu        # Enable GPU acceleration (-ngl 99)
#
# Environment variables:
#   MODELS_DIR  - Path to GGUF model files (default: ./models)

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODELS_DIR="${MODELS_DIR:-$SCRIPT_DIR/models}"
GPU_FLAG=""
NGPU="0"

# Parse args
for arg in "$@"; do
    case "$arg" in
        --gpu) GPU_FLAG="-ngl 99"; NGPU="99" ;;
    esac
done

echo "Starting Vision Model Servers..."
echo "  Models dir: $MODELS_DIR"
echo "  GPU: ${NGPU:-off}"
echo ""

# Kill any existing servers on our ports
pkill -f "llama-server.*(808[0-2])" 2>/dev/null || true
sleep 1

# 1. SmolVLM2-500M (Fastest) - Port 8080
echo "Starting SmolVLM2-500M on port 8080..."
llama-server \
  -m "$MODELS_DIR/SmolVLM2-500M-Video-Instruct-Q4_K_M.gguf" \
  --mmproj "$MODELS_DIR/mmproj-SmolVLM2-500M-Video-Instruct-f16.gguf" \
  --host 0.0.0.0 \
  --port 8080 \
  -c 4096 \
  $GPU_FLAG \
  2>&1 &
SMOLVLM_PID=$!
echo "  PID: $SMOLVLM_PID"

# 2. MiniCPM-V 4.6 (Best Accuracy) - Port 8081
echo "Starting MiniCPM-V 4.6 on port 8081..."
llama-server \
  -m "$MODELS_DIR/MiniCPM-V-4_6-Q4_K_M.gguf" \
  --mmproj "$MODELS_DIR/mmproj-MiniCPM-V-4.6-F16.gguf" \
  --host 0.0.0.0 \
  --port 8081 \
  -c 4096 \
  $GPU_FLAG \
  2>&1 &
MINICPM_PID=$!
echo "  PID: $MINICPM_PID"

# 3. Cosmos-Reason2-2B (Best Reasoning) - Port 8082
echo "Starting Cosmos-Reason2-2B on port 8082..."
llama-server \
  -m "$MODELS_DIR/Cosmos-Reason2-2B-Q4_K_M.gguf" \
  --mmproj "$MODELS_DIR/mmproj-Cosmos-Reason2-2B-F16.gguf" \
  --host 0.0.0.0 \
  --port 8082 \
  -c 4096 \
  $GPU_FLAG \
  2>&1 &
COSMOS_PID=$!
echo "  PID: $COSMOS_PID"

echo ""
echo "All servers starting..."
echo "  SmolVLM2-500M:    http://localhost:8080"
echo "  MiniCPM-V 4.6:    http://localhost:8081"
echo "  Cosmos-Reason2-2B: http://localhost:8082"
echo ""
echo "Wait 10-15 seconds for models to load, then test:"
echo "  python3 $SCRIPT_DIR/test_vlm_models.py --quick"
echo ""
echo "To stop all servers: ./stop_servers.sh"
echo ""

# Wait a bit for servers to start
sleep 15

# Test if servers are running
echo "Testing servers..."
for port in 8080 8081 8082; do
  if curl -s "http://localhost:$port/health" > /dev/null 2>&1; then
    echo "  Port $port: OK"
  else
    echo "  Port $port: Not responding"
  fi
done

echo ""
echo "Done! Run the Python test script to benchmark models."
