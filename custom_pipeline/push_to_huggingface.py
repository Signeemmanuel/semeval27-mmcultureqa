import argparse
import os
from huggingface_hub import HfApi


HAUSA_MODEL_CARD_TEMPLATE = """---
language:
- ha
license: apache-2.0
base_model: Qwen/Qwen3-VL-8B-Instruct
tags:
- qwen3-vl
- qlora
- peft
- vqa
- spoken-vqa
- hausa
- semeval-2027
- mmcultureqa
---

# Qwen3-VL-8B Hausa QLoRA — SemEval-2027 MMCultureQA (`nigeria_ha`)

4-bit QLoRA adapter fine-tuned on **100% of the `qa_nigeria_ha` training split (9,385 rows, 2 epochs, `r=32`, `alpha=64`)** for culturally grounded Hausa Textual VQA (Task 2) and Spoken VQA (Task 1, paired with `facebook/mms-1b-all` `hau` CTC ASR).

## Dev Results (`QCRI/MMCQA-SemEval27`, n=1,000)

| Pipeline | Task | BERTScore-F1 | Precision | Recall | BLEU | ROUGE-L |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Zero-Shot Direct | Task 2 | 0.5248 | 0.5076 | 0.5469 | 2.76 | 0.0902 |
| NLLB-200-1.3B Pivot | Task 2 | 0.6071 | 0.5868 | 0.6343 | 7.07 | 0.2188 |
| **Full 9.4k QLoRA (This Adapter)** | **Task 2** | **0.7627** | **0.7672** | **0.7604** | **28.99** | **0.4638** |
| **`MMS-1B (hau)` -> Full QLoRA** | **Task 1** | **0.7213** | **0.7255** | **0.7195** | **23.49** | **0.4073** |

* **Author:** Emmanuel Signe Josue (MSc AI for Science, AIMS South Africa)
* **Code:** https://github.com/Signeemmanuel/semeval27-mmcultureqa
"""

ENGLISH_MODEL_CARD_TEMPLATE = """---
language:
- en
license: apache-2.0
base_model: Qwen/Qwen3-VL-8B-Instruct
tags:
- qwen3-vl
- qlora
- peft
- vqa
- spoken-vqa
- semeval-2027
- mmcultureqa
---

# Qwen3-VL-8B MENA English QLoRA — SemEval-2027 MMCultureQA (`mena_en`)

4-bit QLoRA adapter fine-tuned on **100% of the `qa_mena_en` training split (10,000 rows, 2 epochs, `r=32`, `alpha=64`)** for culturally grounded MENA English Textual VQA (Task 2) and Spoken VQA (Task 1, paired with `openai/whisper-large-v3`).

## Dev Results (`QCRI/MMCQA-SemEval27`, n=1,000)

| Pipeline | Task | BERTScore-F1 | Precision | Recall | BLEU | ROUGE-L |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Zero-Shot Direct | Task 2 | 0.8198 | 0.8416 | 0.8025 | 21.66 | 0.4130 |
| **Full 10k QLoRA (This Adapter)** | **Task 2** | **0.8619** | **0.8688** | **0.8569** | **33.24** | **0.5177** |
| **`Whisper-large-v3` -> Full QLoRA** | **Task 1** | **0.8607** | **0.8672** | **0.8560** | **32.82** | **0.5151** |

* **Author:** Emmanuel Signe Josue (MSc AI for Science, AIMS South Africa)
* **Code:** https://github.com/Signeemmanuel/semeval27-mmcultureqa
"""

ARCHIVE_DATASET_CARD_TEMPLATE = """---
license: apache-2.0
task_categories:
- visual-question-answering
language:
- ha
- en
tags:
- semeval-2027
- mmcultureqa
- evaluation-artifacts
---

# SemEval-2027 MMCultureQA — Experimental Results, Logs, Transcripts & EvalAI Archives

Complete experimental archive for **Emmanuel Signe Josue's** SemEval-2027 MMCultureQA pipeline (`nigeria_ha` and `mena_en`).

## Contents
* `outputs/`: All model predictions (`.jsonl`) and validated EvalAI submission archives (`submit_*.zip`).
* `logs/`: Official `mmBERT-base` JSON scores, `experiment_metrics_summary.csv`, `Whisper` / `MMS-1B` ASR transcripts, failure taxonomy JSON, QLoRA training CSVs, and 100-item error-analysis worksheets.
* `figures/`: Publication-grade vector `.pdf` figures.

*(Raw dataset images and audio are not duplicated here; fetch them from `QCRI/MMCQA-SemEval27`.)*
"""


def upload_model_adapter(
    hf_api: HfApi,
    local_adapter_directory: str,
    target_repo_id: str,
    model_card_markdown: str,
    is_private: bool,
) -> None:
    if not os.path.isdir(local_adapter_directory):
        print(f"[SKIP] Missing adapter folder: {local_adapter_directory}")
        return

    print(f"\n=== Uploading Model Adapter -> {target_repo_id} (private={is_private}) ===")
    hf_api.create_repo(repo_id=target_repo_id, repo_type="model", private=is_private, exist_ok=True)
    hf_api.upload_folder(
        folder_path=local_adapter_directory,
        repo_id=target_repo_id,
        repo_type="model",
        commit_message="Upload full-dataset QLoRA adapter and processor files",
    )
    hf_api.upload_file(
        path_or_fileobj=model_card_markdown.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=target_repo_id,
        repo_type="model",
        commit_message="Add model card with SemEval-2027 MMCultureQA dev results",
    )
    print(f"[OK] https://huggingface.co/{target_repo_id}")


def upload_results_and_archives(
    hf_api: HfApi,
    archive_repo_id: str,
    is_private: bool,
) -> None:
    print(f"\n=== Uploading Results, Logs, Figures & Archives -> {archive_repo_id} (private={is_private}) ===")
    hf_api.create_repo(repo_id=archive_repo_id, repo_type="dataset", private=is_private, exist_ok=True)
    hf_api.upload_file(
        path_or_fileobj=ARCHIVE_DATASET_CARD_TEMPLATE.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=archive_repo_id,
        repo_type="dataset",
        commit_message="Add archive dataset card",
    )

    folders_to_archive = ["outputs", "logs", "figures"]
    for local_folder in folders_to_archive:
        if not os.path.isdir(local_folder):
            print(f"[SKIP] Folder not found: {local_folder}")
            continue
        print(f"Uploading {local_folder}/ -> {archive_repo_id}/{local_folder}/ ...")
        hf_api.upload_folder(
            folder_path=local_folder,
            path_in_repo=local_folder,
            repo_id=archive_repo_id,
            repo_type="dataset",
            commit_message=f"Upload {local_folder} artifacts and archives",
        )
    print(f"[OK] https://huggingface.co/datasets/{archive_repo_id}")


def parse_command_line_arguments() -> argparse.Namespace:
    argument_parser = argparse.ArgumentParser(description="Push trained adapters, predictions, logs, and PDFs to Hugging Face Hub")
    argument_parser.add_argument("--hf-username", default=None, help="Hugging Face username/org (auto-detected if omitted)")
    argument_parser.add_argument("--private", action="store_true", help="Create repositories as private (recommended during competition)")
    argument_parser.add_argument("--include-partial-checkpoints", action="store_true", help="Also upload epoch_1/latest/4k adapters into archive")
    return argument_parser.parse_args()


def main() -> None:
    arguments = parse_command_line_arguments()
    hf_api = HfApi()
    authenticated_user = arguments.hf_username or hf_api.whoami()["name"]
    print(f"Authenticated Hugging Face namespace: {authenticated_user}")

    upload_model_adapter(
        hf_api=hf_api,
        local_adapter_directory="checkpoints/qwen3vl8b_ha_qlora_full/best",
        target_repo_id=f"{authenticated_user}/qwen3-vl-8b-mmcultureqa-hausa-qlora",
        model_card_markdown=HAUSA_MODEL_CARD_TEMPLATE,
        is_private=arguments.private,
    )

    upload_model_adapter(
        hf_api=hf_api,
        local_adapter_directory="checkpoints/qwen3vl8b_en_qlora_full/best",
        target_repo_id=f"{authenticated_user}/qwen3-vl-8b-mmcultureqa-mena-en-qlora",
        model_card_markdown=ENGLISH_MODEL_CARD_TEMPLATE,
        is_private=arguments.private,
    )

    archive_repo_id = f"{authenticated_user}/semeval27-mmcultureqa-results-and-artifacts"
    upload_results_and_archives(
        hf_api=hf_api,
        archive_repo_id=archive_repo_id,
        is_private=arguments.private,
    )

    if arguments.include_partial_checkpoints and os.path.isdir("checkpoints"):
        print("Uploading full checkpoints/ tree to archive repo...")
        hf_api.upload_folder(
            folder_path="checkpoints",
            path_in_repo="checkpoints",
            repo_id=archive_repo_id,
            repo_type="dataset",
            commit_message="Upload all intermediate and epoch checkpoints",
        )

    print("\nAll Hugging Face uploads completed successfully.")


if __name__ == "__main__":
    main()
