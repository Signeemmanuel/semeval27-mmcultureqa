import argparse
import gc
import json
import os
import librosa
import pyarrow.parquet as pyarrow_parquet
import soundfile
import torch
from transformers import (
    AutoModelForSpeechSeq2Seq,
    AutoProcessor,
    Wav2Vec2ForCTC,
    pipeline,
)

from translation_utils import translate_texts_in_batches
from vlm_engine import DEFAULT_VISION_LANGUAGE_MODEL_ID, run_resumable_vlm_inference

ENGLISH_ASR_MODEL_ID = "openai/whisper-large-v3"
HAUSA_ASR_MODEL_ID = "facebook/mms-1b-all"
TARGET_ASR_SAMPLING_RATE_HZ = 16_000


def load_audio_at_16khz(audio_file_path: str):
    waveform_array, original_sampling_rate = soundfile.read(audio_file_path, dtype="float32")
    if waveform_array.ndim > 1:
        waveform_array = waveform_array.mean(axis=1)
    if original_sampling_rate != TARGET_ASR_SAMPLING_RATE_HZ:
        waveform_array = librosa.resample(
            waveform_array,
            orig_sr=original_sampling_rate,
            target_sr=TARGET_ASR_SAMPLING_RATE_HZ,
        )
    return waveform_array


def transcribe_english_whisper(
    audio_file_paths: list[str],
    item_ids: list[str],
    transcript_output_path: str,
) -> dict[str, str]:
    existing_transcripts = load_existing_transcripts(transcript_output_path)
    pending_pairs = [
        (item_id, audio_path)
        for item_id, audio_path in zip(item_ids, audio_file_paths)
        if item_id not in existing_transcripts
    ]
    if not pending_pairs:
        return existing_transcripts

    compute_dtype = (
        torch.bfloat16
        if (torch.cuda.is_available() and torch.cuda.is_bf16_supported())
        else torch.float16
    )
    device_index = 0 if torch.cuda.is_available() else -1

    print(f"[ASR English] Loading {ENGLISH_ASR_MODEL_ID}...")
    whisper_model = AutoModelForSpeechSeq2Seq.from_pretrained(
        ENGLISH_ASR_MODEL_ID,
        torch_dtype=compute_dtype,
        low_cpu_mem_usage=True,
    )
    if torch.cuda.is_available():
        whisper_model = whisper_model.to("cuda")
    whisper_processor = AutoProcessor.from_pretrained(ENGLISH_ASR_MODEL_ID)

    asr_pipeline = pipeline(
        "automatic-speech-recognition",
        model=whisper_model,
        tokenizer=whisper_processor.tokenizer,
        feature_extractor=whisper_processor.feature_extractor,
        torch_dtype=compute_dtype,
        device=device_index,
    )

    with open(transcript_output_path, "a", encoding="utf-8") as transcript_file_handle:
        for index, (item_id, audio_path) in enumerate(pending_pairs, start=1):
            waveform_16k = load_audio_at_16khz(audio_path)
            asr_result = asr_pipeline(
                {"raw": waveform_16k, "sampling_rate": TARGET_ASR_SAMPLING_RATE_HZ},
                generate_kwargs={"language": "english", "task": "transcribe"},
            )
            transcript_text = asr_result["text"].strip()
            existing_transcripts[item_id] = transcript_text
            transcript_file_handle.write(
                json.dumps({"id": item_id, "transcript": transcript_text}, ensure_ascii=False) + "\n"
            )
            transcript_file_handle.flush()
            if index % 50 == 0 or index == len(pending_pairs):
                print(f"  Whisper ASR: {index}/{len(pending_pairs)}", flush=True)

    del asr_pipeline, whisper_model, whisper_processor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return existing_transcripts


def transcribe_hausa_mms(
    audio_file_paths: list[str],
    item_ids: list[str],
    transcript_output_path: str,
) -> dict[str, str]:
    existing_transcripts = load_existing_transcripts(transcript_output_path)
    pending_pairs = [
        (item_id, audio_path)
        for item_id, audio_path in zip(item_ids, audio_file_paths)
        if item_id not in existing_transcripts
    ]
    if not pending_pairs:
        return existing_transcripts

    compute_device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[ASR Hausa] Loading {HAUSA_ASR_MODEL_ID} with 'hau' adapter...")
    mms_processor = AutoProcessor.from_pretrained(HAUSA_ASR_MODEL_ID)
    mms_model = Wav2Vec2ForCTC.from_pretrained(HAUSA_ASR_MODEL_ID)
    mms_processor.tokenizer.set_target_lang("hau")
    mms_model.load_adapter("hau")
    mms_model = mms_model.to(compute_device)
    mms_model.eval()

    with open(transcript_output_path, "a", encoding="utf-8") as transcript_file_handle:
        for index, (item_id, audio_path) in enumerate(pending_pairs, start=1):
            waveform_16k = load_audio_at_16khz(audio_path)
            audio_inputs = mms_processor(
                waveform_16k,
                sampling_rate=TARGET_ASR_SAMPLING_RATE_HZ,
                return_tensors="pt",
            ).to(compute_device)

            with torch.inference_mode():
                logits = mms_model(**audio_inputs).logits
            predicted_ids = torch.argmax(logits, dim=-1)[0]
            transcript_text = mms_processor.decode(predicted_ids).strip()

            existing_transcripts[item_id] = transcript_text
            transcript_file_handle.write(
                json.dumps({"id": item_id, "transcript": transcript_text}, ensure_ascii=False) + "\n"
            )
            transcript_file_handle.flush()
            if index % 100 == 0 or index == len(pending_pairs):
                print(f"  MMS-Hausa ASR: {index}/{len(pending_pairs)}", flush=True)

    del mms_model, mms_processor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return existing_transcripts


def load_existing_transcripts(transcript_output_path: str) -> dict[str, str]:
    transcripts: dict[str, str] = {}
    if not os.path.exists(transcript_output_path):
        return transcripts
    with open(transcript_output_path, "r", encoding="utf-8") as transcript_file_handle:
        for raw_line in transcript_file_handle:
            stripped_line = raw_line.strip()
            if stripped_line:
                parsed_record = json.loads(stripped_line)
                transcripts[str(parsed_record["id"])] = parsed_record["transcript"]
    return transcripts


def parse_command_line_arguments() -> argparse.Namespace:
    argument_parser = argparse.ArgumentParser(description="Task 1 (Spoken VQA) ASR + VLM Cascade")
    argument_parser.add_argument("--track", required=True, choices=["en", "ha"])
    argument_parser.add_argument("--split", required=True, choices=["dev", "devtest"])
    argument_parser.add_argument("--strategy", default="auto", choices=["auto", "direct", "pivot"])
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
    resolved_strategy = (
        ("direct" if arguments.track == "en" else "pivot")
        if arguments.strategy == "auto"
        else arguments.strategy
    )

    parquet_input_path = os.path.join(
        arguments.media_root,
        "rows",
        f"sqa_{region_name}_{arguments.split}_{arguments.track}.parquet",
    )
    dataset_rows = pyarrow_parquet.read_table(parquet_input_path).to_pylist()
    if arguments.limit is not None:
        dataset_rows = dataset_rows[: arguments.limit]

    os.makedirs("outputs", exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    transcript_output_path = f"logs/sqa_{region_name}_{arguments.track}_{arguments.split}_asr_transcripts.jsonl"
    final_output_path = arguments.output_path or (
        f"outputs/prediction_sqa_{region_name}_{arguments.track}_{arguments.split}_{resolved_strategy}.jsonl"
    )

    item_ids = [str(row["id"]) for row in dataset_rows]
    audio_file_paths = [os.path.join(arguments.media_root, row["audio"]) for row in dataset_rows]

    # Stage 1: ASR
    if arguments.track == "en":
        transcripts_by_id = transcribe_english_whisper(audio_file_paths, item_ids, transcript_output_path)
    else:
        transcripts_by_id = transcribe_hausa_mms(audio_file_paths, item_ids, transcript_output_path)

    ordered_transcripts = [transcripts_by_id[item_id] for item_id in item_ids]

    if resolved_strategy == "direct":
        prepared_items = [
            {
                "id": str(row["id"]),
                "image": row["image"],
                "question_for_vlm": transcript,
            }
            for row, transcript in zip(dataset_rows, ordered_transcripts)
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

    # Stage 2 (Pivot for Hausa): Translate MMS Hausa transcript -> English -> VLM -> Hausa
    english_questions = translate_texts_in_batches(
        source_texts=ordered_transcripts,
        source_language_code="hau_Latn",
        target_language_code="eng_Latn",
    )
    english_intermediate_output_path = (
        f"logs/sqa_{region_name}_{arguments.track}_{arguments.split}_english_vlm_answers.jsonl"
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

    with open(final_output_path, "w", encoding="utf-8") as final_file_handle:
        for row, hausa_answer in zip(dataset_rows, hausa_answers):
            final_file_handle.write(
                json.dumps({"id": str(row["id"]), "answer": hausa_answer}, ensure_ascii=False) + "\n"
            )

    print(f"Saved Task 1 Spoken VQA predictions -> {final_output_path}")


if __name__ == "__main__":
    main()