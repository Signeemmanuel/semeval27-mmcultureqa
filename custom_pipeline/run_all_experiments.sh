#!/usr/bin/env bash
set -euo pipefail

mkdir -p logs figures outputs
LOG_FILE="logs/master_pipeline_$(date +%Y%m%d_%H%M%S).log"

{
  # 1. Task 2 (Textual VQA) - Dev & Devtest
  python custom_pipeline/infer_textual_vqa.py --track en --split dev --strategy direct
  python custom_pipeline/infer_textual_vqa.py --track en --split devtest --strategy direct

  # Hausa ablation: zero-shot direct baseline (dev) vs NLLB+English Pivot (dev & devtest)
  python custom_pipeline/infer_textual_vqa.py --track ha --split dev --strategy direct
  python custom_pipeline/infer_textual_vqa.py --track ha --split dev --strategy pivot
  python custom_pipeline/infer_textual_vqa.py --track ha --split devtest --strategy pivot

  # 2. Task 1 (Spoken VQA) - Dev & Devtest
  python custom_pipeline/infer_spoken_vqa.py --track en --split dev
  python custom_pipeline/infer_spoken_vqa.py --track en --split devtest
  python custom_pipeline/infer_spoken_vqa.py --track ha --split dev
  python custom_pipeline/infer_spoken_vqa.py --track ha --split devtest

  # 3. Validate all devtest files, score all dev runs, export PDFs & error sheets
  python custom_pipeline/evaluate_and_plot.py
  python format_checker/check_format.py --pred outputs/prediction_qa_mena_en_devtest_direct.jsonl --lang en --ids ~/mmcqa/rows/qa_mena_devtest_en.parquet
  python format_checker/check_format.py --pred outputs/prediction_sqa_mena_en_devtest_direct.jsonl --lang en --ids ~/mmcqa/rows/sqa_mena_devtest_en.parquet
  python format_checker/check_format.py --pred outputs/prediction_qa_nigeria_ha_devtest_pivot.jsonl --lang ha --ids ~/mmcqa/rows/qa_nigeria_devtest_ha.parquet
  python format_checker/check_format.py --pred outputs/prediction_sqa_nigeria_ha_devtest_pivot.jsonl --lang ha --ids ~/mmcqa/rows/sqa_nigeria_devtest_ha.parquet
} 2>&1 | tee "$LOG_FILE"