from dataclasses import dataclass
import json
import os
import platform
import subprocess
from datetime import datetime, timezone
import torch
import transformers


@dataclass(frozen=True)
class LanguageTrackSpec:
    track_code: str
    region_name: str
    language_name: str
    nllb_language_code: str
    asr_backend: str
    asr_language_identifier: str
    default_strategy: str
    supports_official_downloader: bool
    direct_prompt_instruction: str
    pivot_english_instruction: str


TRACK_REGISTRY: dict[str, LanguageTrackSpec] = {
    "en": LanguageTrackSpec(
        track_code="en",
        region_name="mena",
        language_name="English",
        nllb_language_code="eng_Latn",
        asr_backend="whisper",
        asr_language_identifier="english",
        default_strategy="direct",
        supports_official_downloader=True,
        direct_prompt_instruction=(
            "The image depicts a cultural or everyday scene from the Middle East and North Africa (MENA) region. "
            "Answer the question about the image in English concisely in one complete sentence. "
            "Give only the direct answer without unnecessary preamble."
        ),
        pivot_english_instruction="",
    ),
    "ha": LanguageTrackSpec(
        track_code="ha",
        region_name="nigeria",
        language_name="Hausa",
        nllb_language_code="hau_Latn",
        asr_backend="mms",
        asr_language_identifier="hau",
        default_strategy="qlora",
        supports_official_downloader=False,
        direct_prompt_instruction=(
            "Answer the question about the Nigerian cultural image in Hausa only. "
            "Be concise (1 to 4 words). Do not add explanations."
        ),
        pivot_english_instruction=(
            "The image depicts a cultural or everyday scene from Nigeria. "
            "Answer the question about the image in English as concisely as possible (1 to 4 words). "
            "Give only the direct answer."
        ),
    ),
    # Example template for future expansion (e.g., Egyptian Arabic or Bengali):
    # "arz": LanguageTrackSpec(
    #     track_code="arz",
    #     region_name="mena",
    #     language_name="Egyptian Arabic",
    #     nllb_language_code="arz_Arab",
    #     asr_backend="whisper",
    #     asr_language_identifier="arabic",
    #     default_strategy="direct",
    #     supports_official_downloader=True,
    #     direct_prompt_instruction="Answer the question about the image in Egyptian Arabic concisely.",
    #     pivot_english_instruction="Answer the question about the image in English concisely.",
    # ),
}

MODEL_VERSION_REGISTRY = {
    "vlm_default": "Qwen/Qwen3-VL-8B-Instruct",
    "vlm_lightweight": "Qwen/Qwen3-VL-4B-Instruct",
    "asr_english": "openai/whisper-large-v3",
    "asr_multilingual": "facebook/mms-1b-all",
    "translation_nllb": "facebook/nllb-200-distilled-1.3B",
    "scorer_mmbert": "jhu-clsp/mmBERT-base@c5955035435e2bf121cde7f3c8863ef52ff35d82",
}


def get_git_commit_sha() -> str:
    try:
        completed_process = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return completed_process.stdout.strip()
    except Exception:
        return "unknown"


def write_run_provenance_manifest(
    run_tag: str,
    selected_tracks: list[str],
    selected_tasks: list[str],
    selected_stages: list[str],
    vlm_model_id: str,
    strategy_override: str,
    lora_adapter_directory: str | None,
    artifact_paths: list[str],
) -> str:
    os.makedirs("logs", exist_ok=True)
    manifest_file_path = os.path.join("logs", f"manifest_{run_tag}.json")
    manifest_payload = {
        "run_tag": run_tag,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit_sha": get_git_commit_sha(),
        "hardware": {
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "cuda_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        },
        "configuration": {
            "tracks": selected_tracks,
            "tasks": selected_tasks,
            "stages": selected_stages,
            "vlm_model_id": vlm_model_id,
            "strategy": strategy_override,
            "lora_adapter_directory": lora_adapter_directory,
            "pinned_models": MODEL_VERSION_REGISTRY,
        },
        "generated_artifacts": [
            path for path in artifact_paths if os.path.exists(path)
        ],
    }
    with open(manifest_file_path, "w", encoding="utf-8") as manifest_file_handle:
        json.dump(manifest_payload, manifest_file_handle, indent=2)
    print(f"[Manifest] Saved run provenance -> {manifest_file_path}")
    return manifest_file_path
