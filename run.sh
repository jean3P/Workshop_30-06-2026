#!/usr/bin/env bash
# Run the Wan2.2-S2V workshop container.
# Assumes the model has been downloaded to ./Wan2.2-S2V-14B (see README).
set -euo pipefail

# Ensure host-side mount targets exist (Docker would create them as root otherwise)
mkdir -p outputs examples .hf_cache

# Stop any leftover container with the same name
docker rm -f wan22-workshop 2>/dev/null || true

echo "Starting Wan2.2-S2V workshop container..."
echo "Once it's up, open http://localhost:8888/?token=workshop in your browser."
echo "(If you're on a remote cluster, run 'ssh -L 8888:localhost:8888 <host>' from your laptop first.)"
echo

docker run --rm -it \
    --gpus all \
    --ipc=host \
    --shm-size=16g \
    -p 8888:8888 \
    -v "$(pwd)/Wan2.2-S2V-14B:/workspace/Wan2.2-S2V-14B" \
    -v "$(pwd)/outputs:/workspace/outputs" \
    -v "$(pwd)/examples:/workspace/examples" \
    -v "$(pwd)/.hf_cache:/workspace/.hf_cache" \
    -v "$(pwd)/wan22_audio_workshop.ipynb:/workspace/wan22_audio_workshop.ipynb" \
    --name wan22-workshop \
    wan22-workshop
