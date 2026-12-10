# Hausa Culturally Grounded Textual & Spoken VQA — SemEval-2027 MMCultureQA

End-to-end multimodal pipeline for **SemEval-2027 MMCultureQA** (built on the OASIS dataset), spotlighting **Hausa (`nigeria_ha`)** across **Task 2 (Textual VQA)** and **Task 1 (Spoken VQA)**, alongside **English (`mena_en`)** as a high-resource control track.

By pairing language-specific CTC speech recognition (**Meta `MMS-1B` with the `hau` adapter**) with **full-dataset 4-bit QLoRA adaptation** (`9,385` Nigerian training items, 2 epochs, `r=32`) on **`Qwen/Qwen3-VL-8B-Instruct`**, our Hausa system improves Textual VQA by **+0.2379 BERTScore-F1** (`0.5248 -> 0.7627`) over zero-shot prompting and reaches **0.7213 BERTScore-F1** on Spoken VQA—outperforming zero-shot written VQA even under `16.06%` ASR word error rate.

Built on top of the official [`mmcultureqa-semeval27/mmcultureqa`](https://github.com/mmcultureqa-semeval27/mmcultureqa) evaluation harness (`data/`, `format_checker/`, `scorer/`).

---

## Key Hausa Highlights (`nigeria_ha`)

1. **Zero-Shot Failure & MT Bottleneck:** Zero-shot `Qwen3-VL-8B` collapses into repetitive Hausa priors (`"Kwankwaso da kuma..."`, **0.5248 F1**). Blind text-only `NLLB-200-1.3B` pivoting reaches **0.6071 F1** but mistranslates cultural idioms without visual context (e.g., *itacen gangar* [drum wood] $\rightarrow$ *"bamboo tree"*, *zanen lalle* [henna] $\rightarrow$ *"pencil"*).
2. **Speech Recognition Selection (`MMS-1B` vs. `Whisper-large-v3`):** On a 25-clip Hausa pilot, `Whisper-large-v3` suffers **80.30% WER**, whereas `facebook/mms-1b-all` (`hau` CTC adapter) achieves **14.68% WER** (**65.62 percentage points lower**), and **16.06% WER / 4.60% CER** across all 1,000 `dev` clips.
3. **Curing Early-Epoch Mode Collapse via Full-Dataset Training:** Training on a 4,000-row / 1-epoch subset (`250` steps) caused partial mode collapse (`"Katako"` predicted `207/1,000` times, **0.6748 F1**). Scaling to **100% of `qa_nigeria_train_ha` (`9,385` rows $\times$ 2 epochs, `r=32`, `grad_accum=8`)** eliminated the collapse (`369 -> 423` unique answers; top-1 concentration dropped `20.7% -> 6.5%`), jumping to **0.7627 F1** (Task 2) and **0.7213 F1** (Task 1).
4. **Visual Recovery Under Noisy Speech:** On Hausa Task 1 (`n=1,000`), multimodal visual grounding successfully recovered **34.0%** of items containing ASR transcription errors (`9.4%` ASR-induced failures; `45.4%` visual/cultural failures).

---

## Experimental Results (`dev` Split, n=1,000 per Track)

Official ranking metric: **BERTScore-F1** (`jhu-clsp/mmBERT-base`, layer 17, `idf=False`, no baseline rescaling). All runs achieved **1.00 Coverage** (`1,000/1,000` answered).

### Primary Spotlight: Hausa (`nigeria_ha`)

| System | Task | Training Data | BERTScore-F1 | Precision | Recall | BLEU | ROUGE-L |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-VL-8B` (Zero-Shot Direct) | Task 2 | — | 0.5248 | 0.5076 | 0.5469 | 2.76 | 0.0902 |
| `NLLB-200-1.3B` $\leftrightarrow$ `Qwen3-VL-8B` (Pivot) | Task 2 | — | 0.6071 | 0.5868 | 0.6343 | 7.07 | 0.2188 |
| `Qwen3-VL-8B` + QLoRA (`r=16`, 1 ep) | Task 2 | 4,000 rows | 0.6748 | 0.6808 | 0.6709 | 18.59 | 0.2937 |
| **`Qwen3-VL-8B` + Full QLoRA (`r=32`, 2 ep)** | **Task 2** | **9,385 rows (100%)** | **0.7627** | **0.7672** | **0.7604** | **28.99** | **0.4638** |
| `MMS-1B (hau)` $\rightarrow$ QLoRA (4k, 1 ep) | Task 1 | 4,000 rows | 0.6266 | 0.6328 | 0.6231 | 13.21 | 0.2286 |
| **`MMS-1B (hau)` $\rightarrow$ Full QLoRA (`r=32`, 2 ep)** | **Task 1** | **9,385 rows (100%)** | **0.7213** | **0.7255** | **0.7195** | **23.49** | **0.4073** |

### High-Resource Control Baseline: English (`mena_en`)

| System | Task | Training Data | BERTScore-F1 | Precision | Recall | BLEU | ROUGE-L |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-VL-8B` (Zero-Shot MENA) | Task 2 | — | 0.8198 | 0.8416 | 0.8025 | 21.66 | 0.4130 |
| `Whisper-large-v3` (0.84% WER) $\rightarrow$ Zero-Shot | Task 1 | — | 0.8177 | 0.8394 | 0.8005 | 21.23 | 0.4084 |
| **`Qwen3-VL-8B` + Full QLoRA (`r=32`, 2 ep)** | **Task 2** | **10,000 rows (100%)** | **0.8619** | **0.8688** | **0.8569** | **33.24** | **0.5177** |
| **`Whisper-large-v3` $\rightarrow$ Full QLoRA (`r=32`, 2 ep)** | **Task 1** | **10,000 rows (100%)** | **0.8607** | **0.8672** | **0.8560** | **32.82** | **0.5151** |

---

## Repository Architecture

```text
.
├── custom_pipeline/
│   ├── pipeline_config.py           # Extensible language & pinned-model registry (TRACK_REGISTRY)
│   ├── run_pipeline.py              # Unified orchestrator (--guide, --help, --tracks, --stages, --run-tag)
│   ├── run_all_experiments.sh       # End-to-end reproducible bash log of all experiments
│   ├── download_hausa_data.py       # Downloads qa_nigeria_ha & sqa_nigeria_ha splits/media into ~/mmcqa
│   ├── train_vlm_qlora.py           # Full-dataset 4-bit QLoRA trainer with epoch validation & resumption
│   ├── vlm_engine.py                # Shared resumable VLM inference engine (bfloat16 / 4-bit + LoRA)
│   ├── infer_textual_vqa.py         # Task 2 (Textual VQA: direct, pivot, or QLoRA)
│   ├── infer_spoken_vqa.py          # Task 1 (Spoken VQA: Whisper / MMS-1B hau -> VLM)
│   ├── translation_utils.py         # Batched NLLB-200 translation with VRAM cleanup
│   ├── evaluate_and_plot.py         # Official mmBERT scoring, CSV summaries & vector PDF plots
│   ├── analyze_failure_modes.py     # Corpus ASR WER/CER & Task 2 vs. Task 1 failure-mode taxonomy
│   ├── generate_hausa_only_pdfs.py  # Generates Hausa-focused vector PDF figures for presentations
│   ├── package_submissions.py       # Packages & validates EvalAI-ready .zip submissions
│   └── export_codebase_snapshot.py  # Utility to export repository source into a single text snapshot
├── data/                            # Official upstream MENA downloader
├── format_checker/                  # Official EvalAI JSONL/ZIP submission validator
├── scorer/                          # Official pinned mmBERT-base scorer (EvalAI parity)
├── notebooks/                       # Google Colab T4 backup, audio/image inspection & plotting notebook
├── figures/                         # Generated publication-grade vector PDF figures
├── logs/                            # Structured JSON/CSV metrics, error worksheets & run manifests
└── requirements.txt                 # Standardized CUDA 12.4 + ABI-pinned dependencies
```

---

## Environment Setup

Tested on Google Cloud Compute Engine (`g2-standard-8`: 1x NVIDIA L4 24 GB VRAM, 32 GB RAM, Ubuntu 24.04, CUDA 12.4/12.9).

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

Verify CUDA and `bfloat16` support:

```bash
python -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| BF16:', torch.cuda.is_bf16_supported(), '| GPU:', torch.cuda.get_device_name(0))"
```

---

## Quickstart (Plain-English Guide & Flexible Orchestrator)

For a beginner-friendly walkthrough of all stages and copy-paste commands:

```bash
python custom_pipeline/run_pipeline.py --guide
python custom_pipeline/run_pipeline.py --help
```

Common workflows:

```bash
# 1. Run full Hausa pipeline end-to-end (download -> full QLoRA train -> infer -> score -> PDFs -> zip)
python custom_pipeline/run_pipeline.py --tracks ha --stages all --run-tag qlora_full

# 2. Run a fast 5-sample smoke test on a 16 GB GPU using Qwen3-VL-4B in 4-bit
python custom_pipeline/run_pipeline.py --tracks ha --splits dev --stages download infer --model-id Qwen/Qwen3-VL-4B-Instruct --quantize-4bit --limit 5 --run-tag smoke_4b

# 3. Re-score existing outputs, regenerate vector PDF figures, and repackage EvalAI zips
python custom_pipeline/run_pipeline.py --tracks all --stages evaluate package --run-tag qlora_full
```

*(Note: When running `scorer/score.py` directly on environments without `python3-dev` headers for Triton, prepend `TORCH_COMPILE_DISABLE=1`—`run_pipeline.py` and `evaluate_and_plot.py` handle this automatically.)*

---

## Extending to Additional African & Global Languages

To add a new SemEval-2027 language track (e.g., Amharic `am`, Swahili `sw`, Egyptian Arabic `arz`), add one `LanguageTrackSpec` entry in `custom_pipeline/pipeline_config.py` (`TRACK_REGISTRY`) and run:

```bash
python custom_pipeline/run_pipeline.py --tracks <new_code> --stages all
```

---

## Author & Attribution

* **Author:** Emmanuel Signe Josue (MSc AI for Science, AIMS South Africa)
* **Colab Companion:** [`notebooks/mmcultureqa_colab_analysis_and_figures.ipynb`](notebooks/mmcultureqa_colab_analysis_and_figures.ipynb)
* **License:** Apache-2.0 (preserving upstream license in `LICENSE`)
* **Dataset & Shared Task Citation:**

```bibtex
@article{alam2025everydaymmqa,
  title = {{OASIS}: A Multilingual and Multimodal Dataset for Culturally Grounded Spoken Visual QA},
  author = {Alam, Firoj and Shahroor, Ali Ezzat and Hasan, Md. Arid and Ali, Zien Sheikh and Bhatti, Hunzalah Hassan and Kmainasi, Mohamed Bayan and Chowdhury, Shammur Absar and Mousi, Basel and Dalvi, Fahim and Durrani, Nadir and Milic-Frayling, Natasa},
  journal = {arXiv preprint arXiv:2510.06371},
  year = {2025}
}
```
