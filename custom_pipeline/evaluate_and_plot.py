import csv
import json
import os
import subprocess
import sys
import matplotlib.pyplot as plt
import pandas as pd
import pyarrow.parquet as pyarrow_parquet


def run_official_format_and_score(
    experiment_name: str,
    task_type: str,
    track_code: str,
    split_name: str,
    prediction_jsonl_path: str,
    media_root_directory: str,
) -> dict | None:
    region_name = "mena" if track_code == "en" else "nigeria"
    parquet_path = os.path.join(
        media_root_directory,
        "rows",
        f"{task_type}_{region_name}_{split_name}_{track_code}.parquet",
    )

    print(f"\n=== Validating & Scoring [{experiment_name}] ===")
    subprocess.run(
        [
            sys.executable,
            "format_checker/check_format.py",
            "--pred",
            prediction_jsonl_path,
            "--lang",
            track_code,
            "--ids",
            parquet_path,
        ],
        check=True,
    )

    if split_name == "devtest":
        return None

    os.makedirs("logs", exist_ok=True)
    score_json_path = os.path.join("logs", f"{experiment_name}_scores.json")
    scorer_environment = os.environ.copy()
    scorer_environment["TORCH_COMPILE_DISABLE"] = "1"

    subprocess.run(
        [
            sys.executable,
            "scorer/score.py",
            "--gold",
            parquet_path,
            "--pred",
            prediction_jsonl_path,
            "--lang",
            track_code,
            "--phase",
            split_name,
            "--out",
            score_json_path,
        ],
        check=True,
        env=scorer_environment,
    )

    with open(score_json_path, "r", encoding="utf-8") as score_file_handle:
        score_payload = json.load(score_file_handle)
    metrics_block = score_payload["submission_result"]
    metrics_block["experiment_name"] = experiment_name
    metrics_block["task"] = task_type
    metrics_block["track"] = track_code
    return metrics_block


def generate_pdf_figures(metrics_records: list[dict], media_root_directory: str) -> None:
    if not metrics_records:
        print("No dev metrics found to plot yet.")
        return

    os.makedirs("figures", exist_ok=True)
    metrics_dataframe = pd.DataFrame(metrics_records)
    metrics_dataframe.to_csv("logs/experiment_metrics_summary.csv", index=False)

    # Figure 1: Overall BERTScore-F1 Comparison Across All Experiments
    plt.figure(figsize=(11, 5.5))
    bar_colors = ["#1f77b4" if track == "en" else "#2ca02c" for track in metrics_dataframe["track"]]
    bars = plt.bar(metrics_dataframe["experiment_name"], metrics_dataframe["BERTScore-F1"], color=bar_colors)
    plt.xticks(rotation=30, ha="right", fontsize=8.5)
    plt.ylabel("Official BERTScore-F1 (mmBERT-base, Layer 17)")
    plt.title("MMCultureQA Dev Performance Across Tasks, Languages, and Fine-Tuning Regimes")
    plt.ylim(0.0, 1.0)
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    for bar_patch in bars:
        height_value = bar_patch.get_height()
        plt.text(
            bar_patch.get_x() + bar_patch.get_width() / 2.0,
            height_value + 0.015,
            f"{height_value:.4f}",
            ha="center",
            fontsize=7.5,
        )
    figure_1_path = "figures/mmcultureqa_experiment_comparison_bertscore_f1_en_ha.pdf"
    plt.savefig(figure_1_path, format="pdf", bbox_inches="tight")
    plt.close()
    print(f"Saved vector PDF figure -> {figure_1_path}")

    # Figure 2: Precision vs Recall vs F1 Breakdown
    plt.figure(figsize=(11, 5.5))
    x_positions = list(range(len(metrics_dataframe)))
    bar_width = 0.26
    plt.bar([x - bar_width for x in x_positions], metrics_dataframe["BERTScore-P"], width=bar_width, label="BERTScore-P")
    plt.bar(x_positions, metrics_dataframe["BERTScore-R"], width=bar_width, label="BERTScore-R")
    plt.bar([x + bar_width for x in x_positions], metrics_dataframe["BERTScore-F1"], width=bar_width, label="BERTScore-F1")
    plt.xticks(x_positions, metrics_dataframe["experiment_name"], rotation=30, ha="right", fontsize=8.5)
    plt.ylabel("Score")
    plt.title("BERTScore Precision, Recall, and F1 Breakdown (Dev Split)")
    plt.ylim(0.0, 1.0)
    plt.legend()
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    figure_2_path = "figures/mmcultureqa_precision_recall_f1_breakdown_en_ha.pdf"
    plt.savefig(figure_2_path, format="pdf", bbox_inches="tight")
    plt.close()
    print(f"Saved vector PDF figure -> {figure_2_path}")

    # Figure 3: Answer Word-Length Distribution (Gold vs Best Predicted)
    length_comparison_pairs = [
        ("English Task 2 (Full QLoRA)", os.path.join(media_root_directory, "rows/qa_mena_dev_en.parquet"), "outputs/prediction_qa_mena_en_dev_qlora_full.jsonl"),
        ("Hausa Task 2 (Full QLoRA)", os.path.join(media_root_directory, "rows/qa_nigeria_dev_ha.parquet"), "outputs/prediction_qa_nigeria_ha_dev_qlora_full.jsonl"),
    ]
    valid_pairs = [pair for pair in length_comparison_pairs if os.path.exists(pair[1]) and os.path.exists(pair[2])]
    if valid_pairs:
        _, axes = plt.subplots(1, len(valid_pairs), figsize=(6 * len(valid_pairs), 4.5))
        if len(valid_pairs) == 1:
            axes = [axes]
        for axis, (panel_title, gold_parquet_path, pred_jsonl_path) in zip(axes, valid_pairs):
            gold_lengths = [len(str(row["answer"]).split()) for row in pyarrow_parquet.read_table(gold_parquet_path).to_pylist()]
            with open(pred_jsonl_path, "r", encoding="utf-8") as file_handle:
                pred_lengths = [len(str(json.loads(line)["answer"]).split()) for line in file_handle if line.strip()]
            axis.hist(gold_lengths, bins=20, alpha=0.6, label="Gold Reference", density=True)
            axis.hist(pred_lengths, bins=20, alpha=0.6, label="Model Predicted", density=True)
            axis.set_title(panel_title)
            axis.set_xlabel("Answer Word Count")
            axis.set_ylabel("Density")
            axis.legend()
            axis.grid(True, linestyle="--", alpha=0.3)
        figure_3_path = "figures/answer_word_length_distribution_gold_vs_predicted.pdf"
        plt.savefig(figure_3_path, format="pdf", bbox_inches="tight")
        plt.close()
        print(f"Saved vector PDF figure -> {figure_3_path}")


def export_error_analysis_worksheet(
    media_root_directory: str,
    task2_predictions_path: str,
    task1_predictions_path: str,
    track_code: str,
    sample_count: int = 100,
) -> None:
    if not (os.path.exists(task2_predictions_path) and os.path.exists(task1_predictions_path)):
        return
    region_name = "mena" if track_code == "en" else "nigeria"
    qa_gold_rows = pyarrow_parquet.read_table(
        os.path.join(media_root_directory, "rows", f"qa_{region_name}_dev_{track_code}.parquet")
    ).to_pylist()

    def read_jsonl_map(path: str) -> dict[str, str]:
        with open(path, "r", encoding="utf-8") as file_handle:
            return {str(json.loads(line)["id"]): json.loads(line)["answer"] for line in file_handle if line.strip()}

    task2_map = read_jsonl_map(task2_predictions_path)
    task1_map = read_jsonl_map(task1_predictions_path)

    transcript_path = f"logs/sqa_{region_name}_{track_code}_dev_asr_transcripts.jsonl"
    transcript_map = {}
    if os.path.exists(transcript_path):
        with open(transcript_path, "r", encoding="utf-8") as file_handle:
            transcript_map = {str(json.loads(line)["id"]): json.loads(line)["transcript"] for line in file_handle if line.strip()}

    worksheet_path = f"logs/error_analysis_worksheet_{track_code}_dev.csv"
    with open(worksheet_path, "w", encoding="utf-8", newline="") as csv_handle:
        csv_writer = csv.writer(csv_handle)
        csv_writer.writerow(
            [
                "id",
                "image",
                "gold_question",
                "asr_transcript",
                "gold_answer",
                "task2_predicted_answer",
                "task1_predicted_answer",
                "failure_category_manual",
            ]
        )
        for row in qa_gold_rows[:sample_count]:
            item_id = str(row["id"])
            csv_writer.writerow(
                [
                    item_id,
                    row["image"],
                    row["question"],
                    transcript_map.get(item_id, ""),
                    row["answer"],
                    task2_map.get(item_id, ""),
                    task1_map.get(item_id, ""),
                    "",
                ]
            )
    print(f"Saved error-analysis worksheet -> {worksheet_path}")


if __name__ == "__main__":
    media_root = os.path.expanduser("~/mmcqa")
    experiments_to_evaluate = [
        ("task2_en_direct_dev", "qa", "en", "dev", "outputs/prediction_qa_mena_en_dev_direct.jsonl"),
        ("task1_en_whisper_dev", "sqa", "en", "dev", "outputs/prediction_sqa_mena_en_dev_direct.jsonl"),
        ("task2_en_qlora_full_dev", "qa", "en", "dev", "outputs/prediction_qa_mena_en_dev_qlora_full.jsonl"),
        ("task1_en_whisper_qlora_full_dev", "sqa", "en", "dev", "outputs/prediction_sqa_mena_en_dev_qlora_full.jsonl"),
        ("task2_ha_direct_zeroshot_dev", "qa", "ha", "dev", "outputs/prediction_qa_nigeria_ha_dev_direct.jsonl"),
        ("task2_ha_nllb_pivot_dev", "qa", "ha", "dev", "outputs/prediction_qa_nigeria_ha_dev_pivot.jsonl"),
        ("task2_ha_qlora_4k_dev", "qa", "ha", "dev", "outputs/prediction_qa_nigeria_ha_dev_qlora.jsonl"),
        ("task1_ha_mms_qlora_4k_dev", "sqa", "ha", "dev", "outputs/prediction_sqa_nigeria_ha_dev_qlora.jsonl"),
        ("task2_ha_qlora_full_dev", "qa", "ha", "dev", "outputs/prediction_qa_nigeria_ha_dev_qlora_full.jsonl"),
        ("task1_ha_mms_qlora_full_dev", "sqa", "ha", "dev", "outputs/prediction_sqa_nigeria_ha_dev_qlora_full.jsonl"),
    ]

    collected_metrics = []
    for experiment_name, task_type, track_code, split_name, pred_path in experiments_to_evaluate:
        if os.path.exists(pred_path):
            metrics = run_official_format_and_score(
                experiment_name, task_type, track_code, split_name, pred_path, media_root
            )
            if metrics:
                collected_metrics.append(metrics)

    generate_pdf_figures(collected_metrics, media_root)
    export_error_analysis_worksheet(
        media_root,
        "outputs/prediction_qa_mena_en_dev_qlora_full.jsonl",
        "outputs/prediction_sqa_mena_en_dev_qlora_full.jsonl",
        "en",
    )
    export_error_analysis_worksheet(
        media_root,
        "outputs/prediction_qa_nigeria_ha_dev_qlora_full.jsonl",
        "outputs/prediction_sqa_nigeria_ha_dev_qlora_full.jsonl",
        "ha",
    )
