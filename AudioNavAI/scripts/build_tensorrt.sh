#!/usr/bin/env bash
set -euo pipefail
# Run on the actual NVIDIA target with compatible JetPack/TensorRT.
if [[ $# -ne 2 ]]; then echo "Usage: $0 model.onnx model.engine"; exit 2; fi
trtexec --onnx="$1" --saveEngine="$2" --fp16 --warmUp=500 --duration=10
