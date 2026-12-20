#!/usr/bin/env bash
# Run directly on Unitree G1 PC2 (Jetson Orin NX, Ubuntu 20.04, TensorRT 8.5.2)
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRTEXEC="${TRTEXEC:-/usr/src/tensorrt/bin/trtexec}"
CACHE="${DIR}/.trt85_timing.cache"
FORCE_REBUILD="${FORCE_REBUILD:-0}"
BUILD_YOLOE_TRT="${BUILD_YOLOE_TRT:-0}"

build_engine() {
  local label="$1"
  local onnx_path="$2"
  local engine_path="$3"
  if [[ "${FORCE_REBUILD}" != "1" && -s "${engine_path}" ]]; then
    echo "[SKIP] ${label} already built: ${engine_path}"
    return 0
  fi
  echo "${label} Compiling $(basename "${onnx_path}") -> FP16 TensorRT 8.5 engine..."
  "${TRTEXEC}" --onnx="${onnx_path}" \
    --saveEngine="${engine_path}" --fp16 \
    --timingCacheFile="${CACHE}"
}

build_engine "[1/3]" "${DIR}/generator_obs_encoder.onnx" "${DIR}/generator_obs_encoder_fp16.engine"
build_engine "[2/3]" "${DIR}/generator_denoiser_step.onnx" "${DIR}/generator_denoiser_step_fp16.engine"

YOLOE_ONNX="${DIR}/../yoloe-11s-seg.onnx"
YOLOE_ENG="${DIR}/../yoloe-11s-seg_fp16.engine"
if [[ "${BUILD_YOLOE_TRT}" == "1" && -f "${YOLOE_ONNX}" ]]; then
  build_engine "[3/3]" "${YOLOE_ONNX}" "${YOLOE_ENG}" || \
    echo '[WARN] Optional YOLOE TensorRT engine build failed; falling back to ONNXRuntime CPU.'
else
  echo '[3/3] Skipping optional yoloe-11s-seg TRT build (ORT CPU ~18.8ms; set BUILD_YOLOE_TRT=1 to compile ~12 min).'
fi

echo '[DONE] TensorRT 8.5 engines built successfully in '"${DIR}"
