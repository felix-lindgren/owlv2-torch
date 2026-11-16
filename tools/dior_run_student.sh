#!/usr/bin/env bash
# One self-training student: the 10-shot teacher's recipe at 0.1x its learning rates (override with
# --head-learning-rate 5e-5 --vision-learning-rate 1e-5 --max-steps 3000, the best setting), initialised from the
# teacher, on a pseudo-label file from tools/dior_pseudo_from_dump.py (targets 1.0, ignore boxes 0.5).
# usage: tools/dior_run_student.sh NAME PSEUDO_JSON [extra train_text.py flags]
set -u
NAME=$1; PSEUDO=$2; shift 2
export CUDA_VISIBLE_DEVICES=0 MLFLOW_DISABLE_AGENT_HINT=1
D=/mnt/datasets/sat/dior_coco
.venv/bin/python -u prototype_train/train_text.py \
  --train-annotations "$PSEUDO" --train-images $D/train/images \
  --val-annotations $D/validation/annotations.json --val-images $D/validation/images \
  --model-type base --init-from text_checkpoints/dior_T0_teacher_10shot_vb2_seed0/best.pth \
  --max-steps 1000 --eval-every-steps 100 --batch-size 8 --val-batch-size 16 --num-workers 6 \
  --right-angle-rotations --mosaic-prob 0 --fp16-accumulation --compile --warmup-steps 50 \
  --head-learning-rate 5e-6 --vision-learning-rate 1e-6 --vision-blocks 2 \
  --prompt-profile aerial --class-loss mal --per-class-ap \
  --pseudo-label-threshold 0.9 --pseudo-ignore-threshold 0.4 \
  --output-dir text_checkpoints/$NAME --mlflow --mlflow-experiment DIOR-SelfTraining --mlflow-run-name $NAME \
  "$@" > logs/$NAME.log 2>&1
