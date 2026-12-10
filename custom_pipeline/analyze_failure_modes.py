import collections
import json
import os
import re
import matplotlib.pyplot as plt
import pyarrow.parquet as pyarrow_parquet


def normalize_for_wer(text_value: str) -> list[str]:
    cleaned_text = re.sub(r"[^\w\s]", "", text_value.lower())
    return cleaned_text.split()


def compute_levenshtein_distance(reference_sequence: list[str], hypothesis_sequence: list[str]) -> int:
    ref_len = len(reference_sequence)
    hyp_len = len(hypothesis_sequence)
    dp_table = [[0] * (hyp_len + 1) for _ in range(ref_len + 1)]
    for i in range(ref_len + 1):
        dp_table[i][0] = i
    for j in range(hyp_len + 1):
        dp_table[0][j] = j
    for i in range(1, ref_len + 1):
        for j in range(1, hyp_len + 1):
            substitution_cost = 0 if reference_sequence[i - 1] == hypothesis_sequence[j - 1] else 1
            dp_table[i][j] = min(
                dp_table[i - 1][j] + 1,
                dp_table[i][j - 1] + 1,
                dp_table[i - 1][j - 1] + substitution_cost,
            )
    return dp_table[ref_len][hyp_len]


def compute_corpus_wer_and_cer(gold_questions: list[str], asr_transcripts: list[str]) -> tuple[float, float]:
    total_word_edits = 0
    total_ref_words = 0
    total_char_edits = 0
    total_ref_chars = 0

    for gold_question, asr_transcript in zip(gold_questions, asr_transcripts):
        gold_words = normalize_for_wer(gold_question)
        asr_words = normalize_for_wer(asr_transcript)
        total_word_edits += compute_levenshtein_distance(gold_words, asr_words)
        total_ref_words += max(1, len(gold_words))

        gold_chars = list(re.sub(r"\s+", " ", gold_question.lower().strip()))
        asr_chars = list(re.sub(r"\s+", " ", asr_transcript.lower().strip()))
        total_char_edits += compute_levenshtein_distance(gold_chars, asr_chars)
        total_ref_chars += max(1, len(gold_chars))

    word_error_rate = 100.0 * total_word_edits / max(1, total_ref_words)
    char_error_rate = 100.0 * total_char_edits / max(1, total_ref_chars)
    return word_error_rate, char_error_rate


def load_jsonl_dict(jsonl_path: str, value_key: str) -> dict[str, str]:
    result_map: dict[str, str] = {}
    with open(jsonl_path, "r", encoding="utf-8") as file_handle:
        for raw_line in file_handle:
            stripped_line = raw_line.strip()
            if stripped_line:
                parsed_record = json.loads(stripped_line)
                result_map[str(parsed_record["id"])] = str(parsed_record[value_key])
    return result_map


def token_overlap_f1(prediction_text: str, reference_text: str) -> float:
    pred_tokens = normalize_for_wer(prediction_text)
    ref_tokens = normalize_for_wer(reference_text)
    if not pred_tokens or not ref_tokens:
        return 0.0
    common_counts = collections.Counter(pred_tokens) & collections.Counter(ref_tokens)
    overlap_count = sum(common_counts.values())
    if overlap_count == 0:
        return 0.0
    precision = overlap_count / len(pred_tokens)
    recall = overlap_count / len(ref_tokens)
    return 2.0 * precision * recall / (precision + recall)


def main() -> None:
    media_root_directory = os.path.expanduser("~/mmcqa")
    os.makedirs("figures", exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    track_configs = [
        (
            "English (Whisper-large-v3)",
            "en",
            os.path.join(media_root_directory, "rows/qa_mena_dev_en.parquet"),
            "logs/sqa_mena_en_dev_asr_transcripts.jsonl",
            "outputs/prediction_qa_mena_en_dev_qlora_full.jsonl",
            "outputs/prediction_sqa_mena_en_dev_qlora_full.jsonl",
        ),
        (
            "Hausa (MMS-1B hau)",
            "ha",
            os.path.join(media_root_directory, "rows/qa_nigeria_dev_ha.parquet"),
            "logs/sqa_nigeria_ha_dev_asr_transcripts.jsonl",
            "outputs/prediction_qa_nigeria_ha_dev_qlora_full.jsonl",
            "outputs/prediction_sqa_nigeria_ha_dev_qlora_full.jsonl",
        ),
    ]

    asr_summary_records = []
    taxonomy_summary = {}

    for label, track_code, gold_parquet_path, transcript_path, task2_pred_path, task1_pred_path in track_configs:
        if not (os.path.exists(transcript_path) and os.path.exists(task2_pred_path) and os.path.exists(task1_pred_path)):
            print(f"[SKIP] Missing files for {label}")
            continue

        gold_rows = pyarrow_parquet.read_table(gold_parquet_path).to_pylist()
        transcripts_map = load_jsonl_dict(transcript_path, "transcript")
        task2_map = load_jsonl_dict(task2_pred_path, "answer")
        task1_map = load_jsonl_dict(task1_pred_path, "answer")

        gold_questions = [row["question"] for row in gold_rows]
        asr_transcripts = [transcripts_map.get(str(row["id"]), "") for row in gold_rows]
        word_error_rate, char_error_rate = compute_corpus_wer_and_cer(gold_questions, asr_transcripts)
        asr_summary_records.append((label, word_error_rate, char_error_rate))

        # Automated failure-mode taxonomy comparing Task 2 vs Task 1
        category_counts = collections.Counter()
        for row in gold_rows:
            item_id = str(row["id"])
            gold_answer = str(row["answer"])
            t2_f1 = token_overlap_f1(task2_map.get(item_id, ""), gold_answer)
            t1_f1 = token_overlap_f1(task1_map.get(item_id, ""), gold_answer)
            item_wer = compute_levenshtein_distance(
                normalize_for_wer(row["question"]),
                normalize_for_wer(transcripts_map.get(item_id, "")),
            ) / max(1, len(normalize_for_wer(row["question"])))

            if t2_f1 >= 0.35 and t1_f1 >= 0.35:
                if item_wer > 0.05:
                    category_counts["ASR Error Recovered by Visual Grounding"] += 1
                else:
                    category_counts["Both Tasks Accurate"] += 1
            elif t2_f1 >= 0.35 and t1_f1 < 0.35:
                category_counts["ASR-Induced Failure (Task 1 Only)"] += 1
            elif t2_f1 < 0.35 and t1_f1 >= 0.35:
                category_counts["Task 1 Outperformed Task 2"] += 1
            else:
                category_counts["Visual / Cultural Knowledge Failure (Both)"] += 1

        taxonomy_summary[label] = dict(category_counts)
        print(f"\n=== {label} ===")
        print(f"  ASR Corpus WER: {word_error_rate:.2f}% | CER: {char_error_rate:.2f}%")
        for category_name, count in category_counts.items():
            print(f"  {category_name}: {count} ({count / len(gold_rows) * 100:.1f}%)")

    with open("logs/failure_mode_taxonomy_summary.json", "w", encoding="utf-8") as json_handle:
        json.dump(
            {
                "asr_metrics": [
                    {"track": label, "wer_percent": round(wer, 2), "cer_percent": round(cer, 2)}
                    for label, wer, cer in asr_summary_records
                ],
                "failure_taxonomy": taxonomy_summary,
            },
            json_handle,
            indent=2,
        )

    # PDF Figure 4: ASR WER vs CER Comparison
    if asr_summary_records:
        labels = [record[0] for record in asr_summary_records]
        wer_values = [record[1] for record in asr_summary_records]
        cer_values = [record[2] for record in asr_summary_records]
        x_positions = list(range(len(labels)))
        bar_width = 0.32

        plt.figure(figsize=(7.5, 4.5))
        plt.bar([x - bar_width / 2 for x in x_positions], wer_values, width=bar_width, label="WER (%)", color="#d62728")
        plt.bar([x + bar_width / 2 for x in x_positions], cer_values, width=bar_width, label="CER (%)", color="#ff7f0e")
        plt.xticks(x_positions, labels)
        plt.ylabel("Error Rate (%)")
        plt.title("Task 1 Spoken Question ASR Error Rates (Dev Split, n=1,000)")
        plt.legend()
        plt.grid(axis="y", linestyle="--", alpha=0.4)
        for index, (wer_val, cer_val) in enumerate(zip(wer_values, cer_values)):
            plt.text(index - bar_width / 2, wer_val + 0.5, f"{wer_val:.1f}%", ha="center", fontsize=9)
            plt.text(index + bar_width / 2, cer_val + 0.5, f"{cer_val:.1f}%", ha="center", fontsize=9)
        wer_pdf_path = "figures/task1_asr_wer_cer_comparison_en_ha.pdf"
        plt.savefig(wer_pdf_path, format="pdf", bbox_inches="tight")
        plt.close()
        print(f"Saved vector PDF figure -> {wer_pdf_path}")

    # PDF Figure 5: Stacked Failure-Mode Breakdown
    if taxonomy_summary:
        categories = [
            "Both Tasks Accurate",
            "ASR Error Recovered by Visual Grounding",
            "ASR-Induced Failure (Task 1 Only)",
            "Visual / Cultural Knowledge Failure (Both)",
            "Task 1 Outperformed Task 2",
        ]
        track_labels = list(taxonomy_summary.keys())
        plt.figure(figsize=(9, 5))
        bottom_offsets = [0.0] * len(track_labels)
        palette = ["#2ca02c", "#17becf", "#ff7f0e", "#d62728", "#9467bd"]

        for category_name, color_hex in zip(categories, palette):
            percentages = [
                100.0 * taxonomy_summary[track].get(category_name, 0) / 1000.0
                for track in track_labels
            ]
            plt.bar(track_labels, percentages, bottom=bottom_offsets, label=category_name, color=color_hex)
            bottom_offsets = [b + p for b, p in zip(bottom_offsets, percentages)]

        plt.ylabel("Share of Dev Items (%)")
        plt.title("Systematic Failure-Mode Taxonomy Across Task 2 & Task 1 (n=1,000 per track)")
        plt.ylim(0, 105)
        plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8.5)
        plt.grid(axis="y", linestyle="--", alpha=0.3)
        taxonomy_pdf_path = "figures/failure_mode_taxonomy_breakdown_en_ha.pdf"
        plt.savefig(taxonomy_pdf_path, format="pdf", bbox_inches="tight")
        plt.close()
        print(f"Saved vector PDF figure -> {taxonomy_pdf_path}")


if __name__ == "__main__":
    main()
