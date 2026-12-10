import argparse
import os
import subprocess
import sys
import zipfile

from pipeline_config import (
    MODEL_VERSION_REGISTRY,
    TRACK_REGISTRY,
    write_run_provenance_manifest,
)

NON_TECHNICAL_GUIDE_TEXT = """
================================================================================
  MMCultureQA (SemEval-2027) — PLAIN-ENGLISH USER GUIDE
================================================================================

WHAT THIS PIPELINE DOES:
  This tool runs an AI system that looks at cultural photos and answers
  questions about them—both WRITTEN questions (Task 2) and SPOKEN audio
  questions (Task 1)—in English and Hausa.

WHAT YOU NEED BEFORE STARTING:
  1. An NVIDIA GPU computer (e.g., 24 GB L4) with Python 3.11 activated:
       source .venv/bin/activate
  2. Packages installed once:
       pip install -r requirements.txt

THE 5 STAGES (AUTOMATICALLY RUN IN ORDER):
  1. download -> Fetches photos, audio clips, and questions into ~/mmcqa.
  2. train    -> Fine-tunes the AI model on the full training dataset.
  3. infer    -> Generates AI answers for the Dev and Dev-test questions.
  4. evaluate -> Grades accuracy (BERTScore-F1) and creates PDF charts in figures/.
  5. package  -> Creates ready-to-upload .zip files in outputs/ for EvalAI.

READY-TO-USE COMMANDS (JUST COPY AND PASTE):

  [A] Run EVERYTHING automatically for both English and Hausa:
      python custom_pipeline/run_pipeline.py --tracks all --stages all

  [B] Run ONLY Hausa from start to finish (download -> train -> test -> charts -> zip):
      python custom_pipeline/run_pipeline.py --tracks ha --stages all

  [C] Quick 2-minute test on 5 questions (to verify your setup works):
      python custom_pipeline/run_pipeline.py --tracks ha --splits dev --stages download infer --limit 5

  [D] Only re-score existing answers and regenerate the PDF charts (no GPU needed):
      python custom_pipeline/run_pipeline.py --tracks all --stages evaluate package

  [E] Try a smaller/faster AI model (e.g., Qwen3-VL-4B in 4-bit on a 16 GB GPU):
      python custom_pipeline/run_pipeline.py --tracks ha --model-id Qwen/Qwen3-VL-4B-Instruct --quantize-4bit --run-tag fast_4b

WHERE TO FIND YOUR RESULTS AFTER IT FINISHES:
  * Final scores table : logs/experiment_metrics_summary.csv
  * Presentation charts: figures/*.pdf
  * EvalAI submissions : outputs/submit_*.zip
================================================================================
"""


def execute_shell_command(command_arguments: list[str], extra_environment: dict | None = None) -> None:
    print(f"\n[EXEC] {' '.join(command_arguments)}", flush=True)
    process_environment = os.environ.copy()
    if extra_environment:
        process_environment.update(extra_environment)
    subprocess.run(command_arguments, check=True, env=process_environment)


def resolve_selected_tracks(raw_track_arguments: list[str]) -> list[str]:
    if "all" in raw_track_arguments:
        return list(TRACK_REGISTRY.keys())
    for track_code in raw_track_arguments:
        if track_code not in TRACK_REGISTRY:
            raise ValueError(
                f"Unknown track '{track_code}'. Registered tracks: {list(TRACK_REGISTRY.keys())}"
            )
    return raw_track_arguments


def resolve_selected_stages(raw_stage_arguments: list[str]) -> list[str]:
    ordered_all_stages = ["download", "train", "infer", "evaluate", "package"]
    if "all" in raw_stage_arguments:
        return ordered_all_stages
    return raw_stage_arguments


def parse_command_line_arguments() -> argparse.Namespace:
    argument_parser = argparse.ArgumentParser(
        description=(
            "SemEval-2027 MMCultureQA End-to-End Pipeline.\n"
            "Runs data download, AI training, answer generation (written & spoken), "
            "official grading, PDF chart creation, and EvalAI .zip packaging."
        ),
        epilog=(
            "Beginner Examples:\n"
            "  python custom_pipeline/run_pipeline.py --guide\n"
            "  python custom_pipeline/run_pipeline.py --tracks ha --stages all\n"
            "  python custom_pipeline/run_pipeline.py --tracks all --stages evaluate package\n"
            "  python custom_pipeline/run_pipeline.py --tracks ha --splits dev --stages infer --limit 5"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    argument_parser.add_argument(
        "--guide",
        action="store_true",
        help="Print a plain-English, step-by-step guide for non-technical users and exit.",
    )
    argument_parser.add_argument(
        "--tracks",
        nargs="+",
        default=["all"],
        help="Which languages to run: 'en' (English), 'ha' (Hausa), or 'all' (default: all).",
    )
    argument_parser.add_argument(
        "--tasks",
        nargs="+",
        default=["qa", "sqa"],
        choices=["qa", "sqa"],
        help="Which tasks to run: 'qa' (written questions), 'sqa' (spoken audio), or both (default).",
    )
    argument_parser.add_argument(
        "--splits",
        nargs="+",
        default=["dev", "devtest"],
        choices=["train", "dev", "devtest"],
        help="Which dataset splits to process (default: dev devtest).",
    )
    argument_parser.add_argument(
        "--stages",
        nargs="+",
        default=["all"],
        choices=["download", "train", "infer", "evaluate", "package", "all"],
        help="Which steps to run: download, train, infer, evaluate, package, or 'all' (default: all).",
    )
    argument_parser.add_argument(
        "--model-id",
        default=MODEL_VERSION_REGISTRY["vlm_default"],
        help="Hugging Face Vision-Language Model name (default: Qwen/Qwen3-VL-8B-Instruct).",
    )
    argument_parser.add_argument(
        "--strategy",
        default="auto",
        choices=["auto", "direct", "pivot", "qlora"],
        help="Answering method: 'auto' picks the best trained/default method automatically.",
    )
    argument_parser.add_argument(
        "--quantize-4bit",
        action="store_true",
        help="Compress the AI model to 4-bit so it fits on smaller 16 GB GPUs (e.g., Colab T4).",
    )
    argument_parser.add_argument(
        "--lora-adapter",
        default=None,
        help="Optional path to a previously trained LoRA adapter folder.",
    )
    argument_parser.add_argument(
        "--epochs",
        type=int,
        default=2,
        help="Number of full training passes (default: 2).",
    )
    argument_parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-4,
        help="Training step size (default: 1e-4).",
    )
    argument_parser.add_argument(
        "--lora-rank",
        type=int,
        default=32,
        help="LoRA adapter capacity rank (default: 32).",
    )
    argument_parser.add_argument(
        "--lora-alpha",
        type=int,
        default=64,
        help="LoRA scaling factor (default: 64).",
    )
    argument_parser.add_argument(
        "--grad-accum-steps",
        type=int,
        default=8,
        help="Batch accumulation steps (default: 8).",
    )
    argument_parser.add_argument(
        "--max-image-side",
        type=int,
        default=512,
        help="Max image width/height in pixels during training (default: 512).",
    )
    argument_parser.add_argument(
        "--train-max-samples",
        type=int,
        default=None,
        help="Optional training row cap for quick tests; leave empty for 100%% of data.",
    )
    argument_parser.add_argument(
        "--resume-adapter",
        default=None,
        help="Path to a saved epoch folder to continue training from.",
    )
    argument_parser.add_argument(
        "--initial-best-val-loss",
        type=float,
        default=float("inf"),
        help="Previous best validation loss when resuming training.",
    )
    argument_parser.add_argument(
        "--media-root",
        default=os.path.expanduser("~/mmcqa"),
        help="Folder where images/audio are stored (default: ~/mmcqa).",
    )
    argument_parser.add_argument(
        "--run-tag",
        default="qlora_full",
        help="Version label for saved outputs and logs (default: qlora_full).",
    )
    argument_parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only answer the first N questions (useful for fast smoke tests).",
    )
    return argument_parser.parse_args()


def main() -> None:
    arguments = parse_command_line_arguments()
    if arguments.guide:
        print(NON_TECHNICAL_GUIDE_TEXT)
        return

    selected_tracks = resolve_selected_tracks(arguments.tracks)
    selected_stages = resolve_selected_stages(arguments.stages)
    generated_artifacts: list[str] = []

    os.makedirs("outputs", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    os.makedirs("figures", exist_ok=True)

    # 1. DOWNLOAD
    if "download" in selected_stages:
        official_tracks = [
            track for track in selected_tracks if TRACK_REGISTRY[track].supports_official_downloader
        ]
        download_splits = list(set(arguments.splits) | ({"train"} if "train" in selected_stages else set()))
        if official_tracks:
            execute_shell_command(
                [
                    sys.executable,
                    "data/download_data.py",
                    "--task",
                    "both",
                    "--tracks",
                    *official_tracks,
                    "--splits",
                    *download_splits,
                    "--root",
                    arguments.media_root,
                ]
            )
        if "ha" in selected_tracks:
            execute_shell_command(
                [
                    sys.executable,
                    "custom_pipeline/download_hausa_data.py",
                    "--splits",
                    *download_splits,
                    "--root",
                    arguments.media_root,
                ]
            )

    # 2. TRAIN (Full dataset by default; supports resuming & hyperparameter sweeps)
    if "train" in selected_stages:
        for track_code in selected_tracks:
            adapter_output_dir = f"checkpoints/vlm_{track_code}_{arguments.run_tag}"
            train_command = [
                sys.executable,
                "custom_pipeline/train_vlm_qlora.py",
                "--track",
                track_code,
                "--media-root",
                arguments.media_root,
                "--model-id",
                arguments.model_id,
                "--output-dir",
                adapter_output_dir,
                "--epochs",
                str(arguments.epochs),
                "--learning-rate",
                str(arguments.learning_rate),
                "--lora-rank",
                str(arguments.lora_rank),
                "--lora-alpha",
                str(arguments.lora_alpha),
                "--gradient-accumulation-steps",
                str(arguments.grad_accum_steps),
                "--max-image-side",
                str(arguments.max_image_side),
                "--initial-best-val-loss",
                str(arguments.initial_best_val_loss),
            ]
            if arguments.train_max_samples is not None:
                train_command.extend(["--max-samples", str(arguments.train_max_samples)])
            if arguments.resume_adapter:
                train_command.extend(["--resume-adapter", arguments.resume_adapter])
            execute_shell_command(
                train_command,
                extra_environment={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
            )
            generated_artifacts.append(os.path.join(adapter_output_dir, "best"))

    # 3. INFER + 4. EVALUATE + 5. PACKAGE (Tracked per run-tag)
    inferred_targets: list[tuple[str, str, str, str]] = []

    for track_code in selected_tracks:
        track_spec = TRACK_REGISTRY[track_code]
        candidate_best_adapter = f"checkpoints/vlm_{track_code}_{arguments.run_tag}/best"
        legacy_best_adapter = f"checkpoints/qwen3vl8b_{track_code}_qlora_full/best"

        if arguments.strategy == "auto":
            if arguments.lora_adapter or os.path.exists(candidate_best_adapter) or os.path.exists(legacy_best_adapter):
                effective_strategy = "qlora"
            else:
                effective_strategy = track_spec.default_strategy
        else:
            effective_strategy = arguments.strategy

        cli_strategy = "direct" if effective_strategy == "qlora" else effective_strategy
        adapter_to_use = None
        if effective_strategy == "qlora":
            adapter_to_use = (
                arguments.lora_adapter
                or (candidate_best_adapter if os.path.exists(candidate_best_adapter) else legacy_best_adapter)
            )

        for task_type in arguments.tasks:
            inference_script = (
                "custom_pipeline/infer_textual_vqa.py"
                if task_type == "qa"
                else "custom_pipeline/infer_spoken_vqa.py"
            )
            for split_name in arguments.splits:
                if split_name == "train":
                    continue

                if arguments.run_tag == "qlora_full" and effective_strategy == "qlora":
                    output_jsonl_path = (
                        f"outputs/prediction_{task_type}_{track_spec.region_name}_{track_code}_{split_name}_qlora_full.jsonl"
                    )
                else:
                    output_jsonl_path = (
                        f"outputs/prediction_{task_type}_{track_spec.region_name}_{track_code}_"
                        f"{split_name}_{effective_strategy}_{arguments.run_tag}.jsonl"
                    )

                if "infer" in selected_stages:
                    command = [
                        sys.executable,
                        inference_script,
                        "--track",
                        track_code,
                        "--split",
                        split_name,
                        "--strategy",
                        cli_strategy,
                        "--media-root",
                        arguments.media_root,
                        "--model-id",
                        arguments.model_id,
                        "--output-path",
                        output_jsonl_path,
                    ]
                    if arguments.quantize_4bit:
                        command.append("--quantize-4bit")
                    if adapter_to_use:
                        command.extend(["--lora-adapter", adapter_to_use])
                    if arguments.limit is not None:
                        command.extend(["--limit", str(arguments.limit)])

                    execute_shell_command(command)
                    generated_artifacts.append(output_jsonl_path)

                inferred_targets.append((task_type, track_code, split_name, output_jsonl_path))

    if "evaluate" in selected_stages:
        for task_type, track_code, split_name, pred_path in inferred_targets:
            if not os.path.exists(pred_path):
                continue
            region_name = TRACK_REGISTRY[track_code].region_name
            parquet_path = os.path.join(
                arguments.media_root,
                "rows",
                f"{task_type}_{region_name}_{split_name}_{track_code}.parquet",
            )
            execute_shell_command(
                [
                    sys.executable,
                    "format_checker/check_format.py",
                    "--pred",
                    pred_path,
                    "--lang",
                    track_code,
                    "--ids",
                    parquet_path,
                ]
            )
            if split_name == "dev" and arguments.limit is None:
                score_out = f"logs/{arguments.run_tag}_{task_type}_{track_code}_{split_name}_scores.json"
                execute_shell_command(
                    [
                        sys.executable,
                        "scorer/score.py",
                        "--gold",
                        parquet_path,
                        "--pred",
                        pred_path,
                        "--lang",
                        track_code,
                        "--phase",
                        split_name,
                        "--out",
                        score_out,
                    ],
                    extra_environment={"TORCH_COMPILE_DISABLE": "1"},
                )
                generated_artifacts.append(score_out)

        execute_shell_command([sys.executable, "custom_pipeline/evaluate_and_plot.py"])
        execute_shell_command([sys.executable, "custom_pipeline/analyze_failure_modes.py"])

    if "package" in selected_stages:
        for task_type, track_code, split_name, pred_path in inferred_targets:
            if split_name != "devtest" or not os.path.exists(pred_path):
                continue
            region_name = TRACK_REGISTRY[track_code].region_name
            parquet_path = os.path.join(
                arguments.media_root,
                "rows",
                f"{task_type}_{region_name}_{split_name}_{track_code}.parquet",
            )
            zip_out = f"outputs/submit_{task_type}_{track_code}_{split_name}_{arguments.run_tag}.zip"
            with zipfile.ZipFile(zip_out, "w", zipfile.ZIP_DEFLATED) as zip_handle:
                zip_handle.write(pred_path, arcname="prediction.jsonl")
            execute_shell_command(
                [
                    sys.executable,
                    "format_checker/check_format.py",
                    "--pred",
                    zip_out,
                    "--lang",
                    track_code,
                    "--ids",
                    parquet_path,
                ]
            )
            generated_artifacts.append(zip_out)

    write_run_provenance_manifest(
        run_tag=arguments.run_tag,
        selected_tracks=selected_tracks,
        selected_tasks=arguments.tasks,
        selected_stages=selected_stages,
        vlm_model_id=arguments.model_id,
        strategy_override=arguments.strategy,
        lora_adapter_directory=arguments.lora_adapter,
        artifact_paths=generated_artifacts,
    )


if __name__ == "__main__":
    main()
