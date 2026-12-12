#!/usr/bin/env bash
# DIOR base 10-shot screening. See docs/flame-teacher-replay.md for the reference run.
set -euo pipefail
if [[ $# != 1 || ! $1 =~ ^[[:alnum:]_][[:alnum:]_.-]*$ ]]; then
    echo "Usage: tools/dior_run_teacher_trial.sh RUN_NAME" >&2
    exit 2
fi
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:$PWD/tools${PYTHONPATH:+:$PYTHONPATH}"
export MLFLOW_DISABLE_AGENT_HINT=1
if [[ ! -v CUDA_VISIBLE_DEVICES ]]; then
    export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
fi

data=${DIOR_ROOT:-/mnt/datasets/sat/dior_coco}
steps=${STEPS:-800}
seed=${SEED:-0}
out=text_checkpoints/$1
mkdir -p text_checkpoints
mkdir "$out"  # Fail on a reused run name before writing logs or checkpoints.

.venv/bin/python -u prototype_train/train_text.py \
    --train-annotations "$data/train/annotations.json" --train-images "$data/train/images" \
    --val-annotations "$data/validation/annotations.json" --val-images "$data/validation/images" \
    --model-type base --shots-per-class 10 --seed "$seed" --vision-blocks 2 \
    --head-learning-rate "${HEAD_LR:-5e-5}" --vision-learning-rate "${VISION_LR:-1e-5}" --class-loss mal \
    --prompt-profile aerial --right-angle-rotations --mosaic-prob 0 \
    --compile --fp16-accumulation --batched-loss --max-targets "${MAX_TARGETS:-256}" \
    --batch-size 8 --val-batch-size 16 --num-workers 6 --persistent-workers \
    --max-steps "$steps" --warmup-steps "$((steps / 20))" --cache-aug-epochs "${CACHE_EPOCHS:-8}" \
    --eval-every-steps "$steps" --eval-max-batches 1 --output-dir "$out" \
    2>&1 | tee "$out/train.log"

.venv/bin/python -u tools/dior_flame_tta.py \
    --checkpoint "$out/final.pth" --compile-fp16-accumulation --pad-drop \
    --seeds "$seed" --support-shots 10 --shots-annotations "$data/train/annotations.json" \
    --support-views none --alphas 2 --tta identity --eval-split validation \
    --save-metrics "$out/validation.json" 2>&1 | tee "$out/validation.log"
