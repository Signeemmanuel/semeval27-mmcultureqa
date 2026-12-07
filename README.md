# SemEval-2027 Task: MMCultureQA — Hausa Pipeline

End-to-end multimodal pipeline for **SemEval-2027 MMCultureQA** (culturally grounded Visual Question Answering), targeting **Task 2 (Textual VQA)** and **Task 1 (Spoken VQA)** across **English (`mena_en`)** and **Hausa (`nigeria_ha`)**.

Built on top of the official [`mmcultureqa-semeval27/mmcultureqa`](https://github.com/mmcultureqa-semeval27/mmcultureqa) starter kit (`data/`, `format_checker/`, `scorer/`).

## Tasks & Selected Tracks

| Task | Modality | English Config | Hausa Config | Primary Metric |
| :--- | :--- | :--- | :--- | :--- |
| **Task 2: Textual VQA** | Image + Written Question -> Short Text Answer | `qa_mena_en` | `qa_nigeria_ha` | BERTScore-F1 (`jhu-clsp/mmBERT-base`, layer 17) |
| **Task 1: Spoken VQA** | Image + Spoken Question (24 kHz Mono WAV) -> Short Text Answer | `sqa_mena_en` | `sqa_nigeria_ha` | BERTScore-F1 (`jhu-clsp/mmBERT-base`, layer 17) |

## Repository Structure

```text
.
├── custom_pipeline/       # Custom data loaders, inference scripts, ASR/VLM cascades, error analysis
├── data/                  # Official MENA data downloader (upstream starter kit)
├── baselines/             # Official Qwen2.5-Omni reference baseline
├── format_checker/        # Official EvalAI JSONL submission validator
├── scorer/                # Official mmBERT-base BERTScore-F1 + BLEU + ROUGE-L scorer
├── bibtex/                # Project BibTeX references
└── outputs/               # Local JSONL prediction files (gitignored)
```

## Compute & Environment Setup

Tested on Google Cloud Compute Engine (`g2-standard-8`: 1x NVIDIA L4 24 GB VRAM, 32 GB RAM, Ubuntu 24.04, CUDA 12.4/12.9).

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate

uv pip install -r requirements.txt
uv pip uninstall torch
uv pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
uv pip install transformers accelerate "datasets>=3.2.0,<4.0.0" "pyarrow==20.0.0" huggingface_hub pillow qwen-vl-utils bitsandbytes soundfile librosa
```

Verify CUDA and `bfloat16` support:

```bash
python -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| BF16:', torch.cuda.is_bf16_supported(), '| GPU:', torch.cuda.get_device_name(0))"
```

## Data Download

All row Parquet files and unpacked media (`images/`, `audio/`) live under `~/mmcqa`.

```bash
# English (MENA: dev & devtest)
python data/download_data.py --task both --tracks en --splits dev devtest --root ~/mmcqa

# Hausa (Nigeria: dev & devtest)
python custom_pipeline/download_hausa_data.py
```

## Inference, Validation & Scoring

```bash
# 1. Validate JSONL submission format before uploading to EvalAI
python format_checker/check_format.py \
    --pred outputs/prediction_qa_en.jsonl \
    --lang en \
    --ids ~/mmcqa/rows/qa_mena_devtest_en.parquet

# 2. Score predictions locally on the labelled dev split
python scorer/score.py \
    --gold ~/mmcqa/rows/qa_mena_dev_en.parquet \
    --pred outputs/prediction_qa_en.jsonl
```

## Evaluation Results (`dev` Split)

| System | Task | Track | BERTScore-F1 | BERTScore-P | BERTScore-R | BLEU | ROUGE-L |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| *Qwen3-VL-8B-Instruct (Zero-Shot)* | Task 2 | `qa_mena_en` | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| *Qwen3-VL-8B-Instruct (Zero-Shot)* | Task 2 | `qa_nigeria_ha` | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| *Whisper-large-v3 + Qwen3-VL-8B* | Task 1 | `sqa_mena_en` | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| *MMS-1B (Hausa) + Qwen3-VL-8B* | Task 1 | `sqa_nigeria_ha` | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |

## Author & Attribution

* **Author:** Emmanuel Signe Josue (MSc AI for Science, AIMS South Africa)
* **License:** Apache-2.0 (preserving upstream license in `LICENSE`)
* **Task & Dataset Citation:**

```bibtex
@article{alam2025everydaymmqa,
  title = {{OASIS}: A Multilingual and Multimodal Dataset for Culturally Grounded Spoken Visual QA},
  author = {Alam, Firoj and Shahroor, Ali Ezzat and Hasan, Md. Arid and Ali, Zien Sheikh and Bhatti, Hunzalah Hassan and Kmainasi, Mohamed Bayan and Chowdhury, Shammur Absar and Mousi, Basel and Dalvi, Fahim and Durrani, Nadir and Milic-Frayling, Natasa},
  journal = {arXiv preprint arXiv:2510.06371},
  year = {2025}
}
```# SemEval-2027 Task: MMCultureQA — English & Hausa Pipeline

End-to-end multimodal pipeline for **SemEval-2027 MMCultureQA** (culturally grounded Visual Question Answering), targeting **Task 2 (Textual VQA)** and **Task 1 (Spoken VQA)** across **English (`mena_en`)** and **Hausa (`nigeria_ha`)**.

Built on top of the official [`mmcultureqa-semeval27/mmcultureqa`](https://github.com/mmcultureqa-semeval27/mmcultureqa) starter kit (`data/`, `format_checker/`, `scorer/`).

## Tasks & Selected Tracks

| Task | Modality | English Config | Hausa Config | Primary Metric |
| :--- | :--- | :--- | :--- | :--- |
| **Task 2: Textual VQA** | Image + Written Question -> Short Text Answer | `qa_mena_en` | `qa_nigeria_ha` | BERTScore-F1 (`jhu-clsp/mmBERT-base`, layer 17) |
| **Task 1: Spoken VQA** | Image + Spoken Question (24 kHz Mono WAV) -> Short Text Answer | `sqa_mena_en` | `sqa_nigeria_ha` | BERTScore-F1 (`jhu-clsp/mmBERT-base`, layer 17) |

## Repository Structure

```text
.
├── custom_pipeline/       # Custom data loaders, inference scripts, ASR/VLM cascades, error analysis
├── data/                  # Official MENA data downloader (upstream starter kit)
├── baselines/             # Official Qwen2.5-Omni reference baseline
├── format_checker/        # Official EvalAI JSONL submission validator
├── scorer/                # Official mmBERT-base BERTScore-F1 + BLEU + ROUGE-L scorer
├── bibtex/                # Project BibTeX references
└── outputs/               # Local JSONL prediction files (gitignored)
```

## Compute & Environment Setup

Tested on Google Cloud Compute Engine (`g2-standard-8`: 1x NVIDIA L4 24 GB VRAM, 32 GB RAM, Ubuntu 24.04, CUDA 12.4/12.9).

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate

uv pip install -r requirements.txt
uv pip uninstall torch
uv pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
uv pip install transformers accelerate "datasets>=3.2.0,<4.0.0" "pyarrow==20.0.0" huggingface_hub pillow qwen-vl-utils bitsandbytes soundfile librosa
```

Verify CUDA and `bfloat16` support:

```bash
python -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| BF16:', torch.cuda.is_bf16_supported(), '| GPU:', torch.cuda.get_device_name(0))"
```

## Data Download

All row Parquet files and unpacked media (`images/`, `audio/`) live under `~/mmcqa`.

```bash
# English (MENA: dev & devtest)
python data/download_data.py --task both --tracks en --splits dev devtest --root ~/mmcqa

# Hausa (Nigeria: dev & devtest)
python custom_pipeline/download_hausa_data.py
```

## Inference, Validation & Scoring

```bash
# 1. Validate JSONL submission format before uploading to EvalAI
python format_checker/check_format.py \
    --pred outputs/prediction_qa_en.jsonl \
    --lang en \
    --ids ~/mmcqa/rows/qa_mena_devtest_en.parquet

# 2. Score predictions locally on the labelled dev split
python scorer/score.py \
    --gold ~/mmcqa/rows/qa_mena_dev_en.parquet \
    --pred outputs/prediction_qa_en.jsonl
```

## Evaluation Results (`dev` Split)

| System | Task | Track | BERTScore-F1 | BERTScore-P | BERTScore-R | BLEU | ROUGE-L |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| *Qwen3-VL-8B-Instruct (Zero-Shot)* | Task 2 | `qa_mena_en` | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| *Qwen3-VL-8B-Instruct (Zero-Shot)* | Task 2 | `qa_nigeria_ha` | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| *Whisper-large-v3 + Qwen3-VL-8B* | Task 1 | `sqa_mena_en` | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| *MMS-1B (Hausa) + Qwen3-VL-8B* | Task 1 | `sqa_nigeria_ha` | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |

## Author & Attribution

* **Author:** Emmanuel Signe Josue (MSc AI for Science, AIMS South Africa)
* **License:** Apache-2.0 (preserving upstream license in `LICENSE`)
* **Task & Dataset Citation:**

```bibtex
@article{alam2025everydaymmqa,
  title = {{OASIS}: A Multilingual and Multimodal Dataset for Culturally Grounded Spoken Visual QA},
  author = {Alam, Firoj and Shahroor, Ali Ezzat and Hasan, Md. Arid and Ali, Zien Sheikh and Bhatti, Hunzalah Hassan and Kmainasi, Mohamed Bayan and Chowdhury, Shammur Absar and Mousi, Basel and Dalvi, Fahim and Durrani, Nadir and Milic-Frayling, Natasa},
  journal = {arXiv preprint arXiv:2510.06371},
  year = {2025}
}
```
