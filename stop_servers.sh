#!/bin/bash
# Stop all vision model servers

echo "Stopping all vision model servers..."
pkill -f "llama-server" 2>/dev/null

if [ $? -eq 0 ]; then
    echo "All servers stopped"
else
    echo "No servers were running"
fi
