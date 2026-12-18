#!/usr/bin/env bash
# Run directly on Unitree G1 PC2 (Jetson Orin NX, Ubuntu 20.04, TensorRT 8.5.2)
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRTEXEC="${TRTEXEC:-/usr/src/tensorrt/bin/trtexec}"

echo '[1/3] Compiling generator_obs_encoder.onnx -> FP16 TensorRT 8.5 engine...'
"${TRTEXEC}" --onnx="${DIR}/generator_obs_encoder.onnx" \
  --saveEngine="${DIR}/generator_obs_encoder_fp16.engine" --fp16

echo '[2/3] Compiling generator_denoiser_step.onnx -> FP16 TensorRT 8.5 engine...'
"${TRTEXEC}" --onnx="${DIR}/generator_denoiser_step.onnx" \
  --saveEngine="${DIR}/generator_denoiser_step_fp16.engine" --fp16

YOLOE_ONNX="${DIR}/../yoloe-11s-seg.onnx"
if [ -f "${YOLOE_ONNX}" ]; then
  echo '[3/3] Compiling yoloe-11s-seg.onnx -> FP16 TensorRT 8.5 engine (~19ms pickup)...'
  "${TRTEXEC}" --onnx="${YOLOE_ONNX}" \
    --saveEngine="${DIR}/../yoloe-11s-seg_fp16.engine" --fp16 || \
    echo '[WARN] Optional YOLOE TensorRT engine build failed; falling back to ONNXRuntime CPU.'
else
  echo '[3/3] Skipping optional yoloe-11s-seg.onnx (file not present).'
fi

echo '[DONE] TensorRT 8.5 engines built successfully in '"${DIR}"
