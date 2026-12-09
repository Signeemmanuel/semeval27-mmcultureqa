import argparse
import os
import subprocess
import sys

from pipeline_config import (
    MODEL_VERSION_REGISTRY,
    TRACK_REGISTRY,
    write_run_provenance_manifest,
)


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
        description="Unified Scalable Orchestrator for SemEval-2027 MMCultureQA"
    )
    argument_parser.add_argument(
        "--tracks",
        nargs="+",
        default=["all"],
        help="Track codes (e.g., en ha) or 'all' for all tracks in TRACK_REGISTRY",
    )
    argument_parser.add_argument(
        "--tasks",
        nargs="+",
        default=["qa", "sqa"],
        choices=["qa", "sqa"],
    )
    argument_parser.add_argument(
        "--splits",
        nargs="+",
        default=["dev", "devtest"],
        choices=["train", "dev", "devtest"],
    )
    argument_parser.add_argument(
        "--stages",
        nargs="+",
        default=["all"],
        choices=["download", "train", "infer", "evaluate", "package", "all"],
    )
    argument_parser.add_argument(
        "--model-id",
        default=MODEL_VERSION_REGISTRY["vlm_default"],
        help="Hugging Face VLM ID (e.g., Qwen/Qwen3-VL-8B-Instruct or Qwen/Qwen3-VL-4B-Instruct)",
    )
    argument_parser.add_argument(
        "--strategy",
        default="auto",
        choices=["auto", "direct", "pivot", "qlora"],
    )
    argument_parser.add_argument("--lora-adapter", default=None)
    argument_parser.add_argument("--quantize-4bit", action="store_true")
    argument_parser.add_argument("--train-max-samples", type=int, default=4000)
    argument_parser.add_argument("--media-root", default=os.path.expanduser("~/mmcqa"))
    argument_parser.add_argument("--run-tag", default="v1_production")
    argument_parser.add_argument("--limit", type=int, default=None)
    return argument_parser.parse_args()


def main() -> None:
    arguments = parse_command_line_arguments()
    selected_tracks = resolve_selected_tracks(arguments.tracks)
    selected_stages = resolve_selected_stages(arguments.stages)
    generated_artifacts: list[str] = []

    # 1. DOWNLOAD STAGE
    if "download" in selected_stages:
        official_tracks = [
            track for track in selected_tracks if TRACK_REGISTRY[track].supports_official_downloader
        ]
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
                    *arguments.splits,
                    "--root",
                    arguments.media_root,
                ]
            )
        if "ha" in selected_tracks:
            download_splits = list(set(arguments.splits) | ({"train"} if "train" in selected_stages else set()))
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

    # 2. TRAIN STAGE (QLoRA adaptation for low-resource tracks)
    default_hausa_adapter_dir = f"checkpoints/qwen3vl8b_hausa_qlora_{arguments.run_tag}"
    if not os.path.exists(default_hausa_adapter_dir) and os.path.exists("checkpoints/qwen3vl8b_hausa_qlora"):
        default_hausa_adapter_dir = "checkpoints/qwen3vl8b_hausa_qlora"

    if "train" in selected_stages and "ha" in selected_tracks:
        train_adapter_dir = arguments.lora_adapter or f"checkpoints/qwen3vl8b_hausa_qlora_{arguments.run_tag}"
        execute_shell_command(
            [
                sys.executable,
                "custom_pipeline/train_hausa_qlora.py",
                "--media-root",
                arguments.media_root,
                "--model-id",
                arguments.model_id,
                "--output-adapter-dir",
                train_adapter_dir,
                "--max-samples",
                str(arguments.train_max_samples),
            ],
            extra_environment={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
        )
        default_hausa_adapter_dir = train_adapter_dir
        generated_artifacts.append(train_adapter_dir)

    # 3. INFERENCE STAGE
    if "infer" in selected_stages:
        for track_code in selected_tracks:
            track_spec = TRACK_REGISTRY[track_code]
            effective_strategy = (
                track_spec.default_strategy if arguments.strategy == "auto" else arguments.strategy
            )

            # Map 'qlora' strategy to direct decoding with adapter
            cli_strategy = "direct" if effective_strategy == "qlora" else effective_strategy
            adapter_to_use = None
            if effective_strategy == "qlora":
                adapter_to_use = arguments.lora_adapter or (
                    default_hausa_adapter_dir if track_code == "ha" else None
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
                    output_jsonl_path = (
                        f"outputs/prediction_{task_type}_{track_spec.region_name}_{track_code}_"
                        f"{split_name}_{effective_strategy}_{arguments.run_tag}.jsonl"
                    )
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

    # 4. EVALUATE & FIGURE GENERATION STAGE
    if "evaluate" in selected_stages:
        execute_shell_command(
            [sys.executable, "custom_pipeline/evaluate_and_plot.py"],
            extra_environment={"TORCH_COMPILE_DISABLE": "1"},
        )
        generated_artifacts.append("figures/mmcultureqa_experiment_comparison_bertscore_f1_en_ha.pdf")

    # 5. SUBMISSION PACKAGING STAGE
    if "package" in selected_stages:
        execute_shell_command([sys.executable, "custom_pipeline/package_submissions.py"])

    write_run_provenance_manifest(
        run_tag=arguments.run_tag,
        selected_tracks=selected_tracks,
        selected_tasks=arguments.tasks,
        selected_stages=selected_stages,
        vlm_model_id=arguments.model_id,
        strategy_override=arguments.strategy,
        lora_adapter_directory=arguments.lora_adapter or default_hausa_adapter_dir,
        artifact_paths=generated_artifacts,
    )


if __name__ == "__main__":
    main()
