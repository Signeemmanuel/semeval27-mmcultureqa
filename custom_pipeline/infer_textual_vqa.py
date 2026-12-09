import argparse
import json
import os
import pyarrow.parquet as pyarrow_parquet

from translation_utils import translate_texts_in_batches
from vlm_engine import DEFAULT_VISION_LANGUAGE_MODEL_ID, run_resumable_vlm_inference


def parse_command_line_arguments() -> argparse.Namespace:
    argument_parser = argparse.ArgumentParser(description="Task 2 (Textual VQA) Pipeline")
    argument_parser.add_argument("--track", required=True, choices=["en", "ha"])
    argument_parser.add_argument("--split", required=True, choices=["dev", "devtest"])
    argument_parser.add_argument("--strategy", default="direct", choices=["direct", "pivot"])
    argument_parser.add_argument("--media-root", default=os.path.expanduser("~/mmcqa"))
    argument_parser.add_argument("--model-id", default=DEFAULT_VISION_LANGUAGE_MODEL_ID)
    argument_parser.add_argument("--quantize-4bit", action="store_true")
    argument_parser.add_argument("--lora-adapter", default=None)
    argument_parser.add_argument("--limit", type=int, default=None)
    argument_parser.add_argument("--output-path", default=None)
    return argument_parser.parse_args()


def main() -> None:
    arguments = parse_command_line_arguments()
    region_name = "mena" if arguments.track == "en" else "nigeria"

    parquet_input_path = os.path.join(
        arguments.media_root,
        "rows",
        f"qa_{region_name}_{arguments.split}_{arguments.track}.parquet",
    )
    dataset_rows = pyarrow_parquet.read_table(parquet_input_path).to_pylist()
    if arguments.limit is not None:
        dataset_rows = dataset_rows[: arguments.limit]

    os.makedirs("outputs", exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    final_output_path = arguments.output_path or (
        f"outputs/prediction_qa_{region_name}_{arguments.track}_{arguments.split}_{arguments.strategy}.jsonl"
    )

    if arguments.strategy == "direct":
        prepared_items = [
            {
                "id": str(row["id"]),
                "image": row["image"],
                "question_for_vlm": row["question"],
            }
            for row in dataset_rows
        ]
        run_resumable_vlm_inference(
            items_to_answer=prepared_items,
            media_root_directory=arguments.media_root,
            output_jsonl_path=final_output_path,
            prompt_key=(arguments.track, "direct"),
            model_id=arguments.model_id,
            use_4bit_quantization=arguments.quantize_4bit,
            lora_adapter_directory=arguments.lora_adapter,
        )
        return

    if arguments.track != "ha":
        raise ValueError("--strategy pivot is designed for non-English tracks (ha).")

    # Stage 1: Translate Hausa questions -> English
    intermediate_artifact_path = (
        f"logs/qa_{region_name}_{arguments.track}_{arguments.split}_pivot_intermediates.jsonl"
    )
    hausa_questions = [row["question"] for row in dataset_rows]
    english_questions = translate_texts_in_batches(
        source_texts=hausa_questions,
        source_language_code="hau_Latn",
        target_language_code="eng_Latn",
    )

    # Stage 2: Run VLM in English (saved to intermediate JSONL for resume & error analysis)
    english_intermediate_output_path = (
        f"logs/qa_{region_name}_{arguments.track}_{arguments.split}_english_vlm_answers.jsonl"
    )
    prepared_items = [
        {
            "id": str(row["id"]),
            "image": row["image"],
            "question_for_vlm": english_question,
        }
        for row, english_question in zip(dataset_rows, english_questions)
    ]
    run_resumable_vlm_inference(
        items_to_answer=prepared_items,
        media_root_directory=arguments.media_root,
        output_jsonl_path=english_intermediate_output_path,
        prompt_key=("ha", "pivot_english"),
        model_id=arguments.model_id,
        use_4bit_quantization=arguments.quantize_4bit,
        max_new_tokens=32,
    )

    # Stage 3: Translate concise English answers -> Hausa
    english_answers_by_id = {}
    with open(english_intermediate_output_path, "r", encoding="utf-8") as intermediate_file_handle:
        for raw_line in intermediate_file_handle:
            parsed_record = json.loads(raw_line)
            english_answers_by_id[str(parsed_record["id"])] = parsed_record["answer"]

    ordered_english_answers = [english_answers_by_id[str(row["id"])] for row in dataset_rows]
    hausa_answers = translate_texts_in_batches(
        source_texts=ordered_english_answers,
        source_language_code="eng_Latn",
        target_language_code="hau_Latn",
        max_new_tokens=48,
    )

    with (
        open(final_output_path, "w", encoding="utf-8") as final_file_handle,
        open(intermediate_artifact_path, "w", encoding="utf-8") as artifact_file_handle,
    ):
        for row, english_question, english_answer, hausa_answer in zip(
            dataset_rows, english_questions, ordered_english_answers, hausa_answers
        ):
            final_file_handle.write(
                json.dumps({"id": str(row["id"]), "answer": hausa_answer}, ensure_ascii=False) + "\n"
            )
            artifact_file_handle.write(
                json.dumps(
                    {
                        "id": str(row["id"]),
                        "hausa_question": row["question"],
                        "english_question": english_question,
                        "english_vlm_answer": english_answer,
                        "hausa_final_answer": hausa_answer,
                        "gold_answer": row.get("answer", ""),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    print(f"Saved Task 2 pivot predictions -> {final_output_path}")
    print(f"Saved intermediate translation logs -> {intermediate_artifact_path}")


if __name__ == "__main__":
    main()