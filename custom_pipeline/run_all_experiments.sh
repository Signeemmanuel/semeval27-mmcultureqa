#!/usr/bin/env bash
set -euo pipefail

mkdir -p logs figures outputs checkpoints

MODEL_ID="${MODEL_ID:-Qwen/Qwen3-VL-8B-Instruct}"
RUN_TAG="${RUN_TAG:-v1_production}"
MEDIA_ROOT="${MEDIA_ROOT:-$HOME/mmcqa}"
LOG_FILE="logs/full_pipeline_${RUN_TAG}_$(date +%Y%m%d_%H%M%S).log"

export TORCH_COMPILE_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

{
  # 1. Data Download (English MENA + Hausa Nigeria)
  python data/download_data.py --task both --tracks en --splits dev devtest --root "$MEDIA_ROOT"
  python custom_pipeline/download_hausa_data.py --splits train dev devtest --root "$MEDIA_ROOT"

  # 2. English Baseline (Task 2 + Task 1, dev & devtest)
  python custom_pipeline/infer_textual_vqa.py --track en --split dev --strategy direct --model-id "$MODEL_ID" --media-root "$MEDIA_ROOT"
  python custom_pipeline/infer_textual_vqa.py --track en --split devtest --strategy direct --model-id "$MODEL_ID" --media-root "$MEDIA_ROOT"
  python custom_pipeline/infer_spoken_vqa.py --track en --split dev --model-id "$MODEL_ID" --media-root "$MEDIA_ROOT"
  python custom_pipeline/infer_spoken_vqa.py --track en --split devtest --model-id "$MODEL_ID" --media-root "$MEDIA_ROOT"

  # 3. Hausa Ablations: Zero-Shot Direct & NLLB Pivot (dev)
  python custom_pipeline/infer_textual_vqa.py --track ha --split dev --strategy direct --model-id "$MODEL_ID" --media-root "$MEDIA_ROOT"
  python custom_pipeline/infer_textual_vqa.py --track ha --split dev --strategy pivot --model-id "$MODEL_ID" --media-root "$MEDIA_ROOT"

  # 4. Hausa QLoRA Adaptation + Task 2 & Task 1 Inference (dev & devtest)
  python custom_pipeline/train_hausa_qlora.py --model-id "$MODEL_ID" --max-samples 4000 --media-root "$MEDIA_ROOT"
  python custom_pipeline/infer_textual_vqa.py --track ha --split dev --strategy direct --lora-adapter checkpoints/qwen3vl8b_hausa_qlora --model-id "$MODEL_ID" --media-root "$MEDIA_ROOT" --output-path outputs/prediction_qa_nigeria_ha_dev_qlora.jsonl
  python custom_pipeline/infer_textual_vqa.py --track ha --split devtest --strategy direct --lora-adapter checkpoints/qwen3vl8b_hausa_qlora --model-id "$MODEL_ID" --media-root "$MEDIA_ROOT" --output-path outputs/prediction_qa_nigeria_ha_devtest_qlora.jsonl
  python custom_pipeline/infer_spoken_vqa.py --track ha --split dev --strategy direct --lora-adapter checkpoints/qwen3vl8b_hausa_qlora --model-id "$MODEL_ID" --media-root "$MEDIA_ROOT" --output-path outputs/prediction_sqa_nigeria_ha_dev_qlora.jsonl
  python custom_pipeline/infer_spoken_vqa.py --track ha --split devtest --strategy direct --lora-adapter checkpoints/qwen3vl8b_hausa_qlora --model-id "$MODEL_ID" --media-root "$MEDIA_ROOT" --output-path outputs/prediction_sqa_nigeria_ha_devtest_qlora.jsonl

  # 5. Official Scoring, Vector PDF Figures, Error Sheets & EvalAI Packaging
  python custom_pipeline/evaluate_and_plot.py
  python custom_pipeline/package_submissions.py
} 2>&1 | tee "$LOG_FILE"
