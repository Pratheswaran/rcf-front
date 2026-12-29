#!/usr/bin/env bash
# Mixed-precision (FP16) ONNX for TensorRT 11 with NVIDIA ModelOpt AutoCast (Week 9, ADR-0012).
#
# TensorRT 11 has no FP16 builder flag: precision is part of the ONNX graph (strongly typed networks).
# ModelOpt pins onnx 1.21 / onnxruntime 1.22 / numpy 2.x, which would downgrade our stack and break
# nuscenes-devkit (numpy < 2), so it runs in its own throw-away venv inside a --rm container as root.
# The main environment is never touched.
#
# Recipe "fp16conv" (the deployed one): Conv/Relu/MaxPool/Resize and data movement in FP16;
# all arithmetic, comparisons and index math in FP32 (index math in FP16 put values in wrong cells:
# max heatmap diff 11.9 -> 1.74). Calibration ranges from 4 real TRAIN frames (32 frames ran out of RAM).
#
# Usage (from the repo root, on the host):
#   python tools/export/dump_calibration.py ...   (inside the dev container; writes checkpoints/calib/train32)
#   tools/export/autocast_fp16.sh [recipe]        recipe: fp16conv (default) | fp16cal
set -euo pipefail
RECIPE=${1:-fp16conv}
MODELOPT_VERSION=0.48.1
SRC=checkpoints/frozen/rcf_fusion_v0.2.onnx
OUT=checkpoints/frozen/rcf_fusion_v0.2_${RECIPE}.onnx
CALIB=checkpoints/calib/train4
EXCLUDE=""
if [ "$RECIPE" = "fp16conv" ]; then
  EXCLUDE="--op_types_to_exclude Add Sub Mul Div MatMul Einsum Softmax Floor Gather Greater GreaterOrEqual Less And Where Clip Log Sigmoid"
elif [ "$RECIPE" != "fp16cal" ]; then
  echo "unknown recipe $RECIPE (fp16conv | fp16cal)" >&2; exit 2
fi
if [ ! -d "$CALIB" ]; then
  mkdir -p "$CALIB"
  for f in 000 008 016 024; do cp "checkpoints/calib/train32/frame_${f}.npz" "$CALIB"/; done
fi
docker run --rm --gpus all --memory=12g --memory-swap=12g -e HOST_UID="$(id -u)" -e HOST_GID="$(id -g)" \
  -v "$(pwd)":/workspace -w /workspace rcf-front-dev:latest bash -c "
  set -e
  python3 -m venv /tmp/mo && /tmp/mo/bin/pip install --quiet 'nvidia-modelopt[onnx]==${MODELOPT_VERSION}'
  /tmp/mo/bin/python -m modelopt.onnx.autocast --onnx_path $SRC --output_path $OUT \
      --calibration_data $CALIB $EXCLUDE --low_precision_type fp16 --keep_io_types \
      > checkpoints/engines/autocast_${RECIPE}.log 2>&1
  grep -E '^INFO:modelopt.onnx.autocast:Converted [0-9]' checkpoints/engines/autocast_${RECIPE}.log
  chown -R \$HOST_UID:\$HOST_GID checkpoints/frozen checkpoints/engines"
docker run --rm --gpus all --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$(pwd)":/workspace -w /workspace \
  rcf-front-dev:latest trtexec --onnx="$OUT" --saveEngine="checkpoints/engines/rcf_fusion_v0.2_${RECIPE}.plan" \
  > "checkpoints/engines/build_${RECIPE}.log" 2>&1
echo "engine: checkpoints/engines/rcf_fusion_v0.2_${RECIPE}.plan"
