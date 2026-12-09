import gc
import json
import os
import time
import torch
from PIL import Image
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

DEFAULT_VISION_LANGUAGE_MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"

PROMPT_INSTRUCTIONS_BY_MODE = {
    ("en", "direct"): (
        "The image depicts a cultural or everyday scene from the Middle East and North Africa (MENA) region. "
        "Answer the question about the image in English concisely in one complete sentence. "
        "Give only the direct answer without unnecessary preamble."
    ),
    ("ha", "direct"): (
        "Answer the question about the Nigerian cultural image in Hausa only. "
        "Be concise (1 to 4 words). Do not add explanations."
    ),
    ("ha", "pivot_english"): (
        "The image depicts a cultural or everyday scene from Nigeria. "
        "Answer the question about the image in English as concisely as possible (1 to 4 words). "
        "Give only the direct answer."
    ),
}


def load_completed_prediction_ids(output_jsonl_path: str) -> set[str]:
    completed_ids: set[str] = set()
    if not os.path.exists(output_jsonl_path):
        return completed_ids
    with open(output_jsonl_path, "r", encoding="utf-8") as existing_file_handle:
        for raw_line in existing_file_handle:
            stripped_line = raw_line.strip()
            if stripped_line:
                parsed_record = json.loads(stripped_line)
                completed_ids.add(str(parsed_record["id"]))
    return completed_ids


def load_vision_language_model(
    model_id: str,
    use_4bit_quantization: bool = False,
    lora_adapter_directory: str | None = None,
) -> tuple[AutoModelForImageTextToText | PeftModel, AutoProcessor]:
    compute_dtype = (
        torch.bfloat16
        if (torch.cuda.is_available() and torch.cuda.is_bf16_supported())
        else torch.float16
    )

    quantization_config = None
    if use_4bit_quantization:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )

    print(
        f"[VLM] Loading {model_id} | dtype={compute_dtype} | "
        f"4bit={use_4bit_quantization} | lora_adapter={lora_adapter_directory}..."
    )
    multimodal_processor = AutoProcessor.from_pretrained(model_id)
    vision_language_model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        torch_dtype=compute_dtype,
        device_map="auto",
        quantization_config=quantization_config,
    )
    if lora_adapter_directory is not None:
        vision_language_model = PeftModel.from_pretrained(
            vision_language_model,
            lora_adapter_directory,
        )
    vision_language_model.eval()
    return vision_language_model, multimodal_processor


def release_vision_language_model(
    vision_language_model: AutoModelForImageTextToText | PeftModel,
    multimodal_processor: AutoProcessor,
) -> None:
    del vision_language_model
    del multimodal_processor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_resumable_vlm_inference(
    items_to_answer: list[dict],
    media_root_directory: str,
    output_jsonl_path: str,
    prompt_key: tuple[str, str],
    model_id: str = DEFAULT_VISION_LANGUAGE_MODEL_ID,
    use_4bit_quantization: bool = False,
    lora_adapter_directory: str | None = None,
    max_new_tokens: int = 64,
    verbose_sample_limit: int = 5,
) -> None:
    completed_ids = load_completed_prediction_ids(output_jsonl_path)
    pending_items = [item for item in items_to_answer if str(item["id"]) not in completed_ids]

    print(
        f"[VLM Inference] Output={output_jsonl_path} | total={len(items_to_answer)} | "
        f"already_done={len(completed_ids)} | pending={len(pending_items)}"
    )
    if not pending_items:
        return

    os.makedirs(os.path.dirname(output_jsonl_path), exist_ok=True)
    instruction_text = PROMPT_INSTRUCTIONS_BY_MODE[prompt_key]
    vision_language_model, multimodal_processor = load_vision_language_model(
        model_id=model_id,
        use_4bit_quantization=use_4bit_quantization,
        lora_adapter_directory=lora_adapter_directory,
    )

    start_timestamp = time.time()
    with open(output_jsonl_path, "a", encoding="utf-8") as prediction_file_handle:
        for item_index, item_record in enumerate(pending_items, start=1):
            image_file_path = os.path.join(media_root_directory, item_record["image"])
            with Image.open(image_file_path) as raw_image:
                loaded_image = raw_image.convert("RGB")

            chat_messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": loaded_image},
                        {
                            "type": "text",
                            "text": f"{instruction_text}\nQuestion: {item_record['question_for_vlm']}",
                        },
                    ],
                }
            ]

            model_inputs = multimodal_processor.apply_chat_template(
                chat_messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            )
            model_inputs.pop("token_type_ids", None)
            model_inputs = {
                tensor_key: tensor_value.to(vision_language_model.device)
                if torch.is_tensor(tensor_value)
                else tensor_value
                for tensor_key, tensor_value in model_inputs.items()
            }

            with torch.inference_mode():
                generated_token_ids = vision_language_model.generate(
                    **model_inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                )

            prompt_token_length = model_inputs["input_ids"].shape[1]
            answer_token_ids = generated_token_ids[0, prompt_token_length:]
            predicted_answer = multimodal_processor.decode(
                answer_token_ids,
                skip_special_tokens=True,
            ).strip()

            output_record = {
                "id": str(item_record["id"]),
                "answer": predicted_answer,
            }
            prediction_file_handle.write(json.dumps(output_record, ensure_ascii=False) + "\n")
            prediction_file_handle.flush()

            if item_index <= verbose_sample_limit:
                print(
                    f"  [{item_index}/{len(pending_items)}] Q: {item_record['question_for_vlm']}\n"
                    f"    Pred: {predicted_answer}"
                )
            elif item_index % 50 == 0 or item_index == len(pending_items):
                items_per_second = item_index / (time.time() - start_timestamp)
                remaining_minutes = (len(pending_items) - item_index) / items_per_second / 60.0
                print(
                    f"  Progress: {item_index}/{len(pending_items)} | "
                    f"{items_per_second:.2f} items/s | ETA {remaining_minutes:.1f} min",
                    flush=True,
                )

    release_vision_language_model(vision_language_model, multimodal_processor)
