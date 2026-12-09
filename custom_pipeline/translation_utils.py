import gc
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

DEFAULT_TRANSLATION_MODEL_ID = "facebook/nllb-200-distilled-1.3B"


def translate_texts_in_batches(
    source_texts: list[str],
    source_language_code: str,
    target_language_code: str,
    translation_model_id: str = DEFAULT_TRANSLATION_MODEL_ID,
    batch_size: int = 32,
    max_new_tokens: int = 128,
) -> list[str]:
    if not source_texts:
        return []

    compute_device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_dtype = (
        torch.bfloat16
        if (torch.cuda.is_available() and torch.cuda.is_bf16_supported())
        else torch.float16
    )
    if compute_device == "cpu":
        compute_dtype = torch.float32

    print(
        f"[Translation] Loading {translation_model_id} "
        f"({source_language_code} -> {target_language_code}) on {compute_device}..."
    )
    translation_tokenizer = AutoTokenizer.from_pretrained(
        translation_model_id,
        src_lang=source_language_code,
    )
    translation_model = AutoModelForSeq2SeqLM.from_pretrained(
        translation_model_id,
        torch_dtype=compute_dtype,
    ).to(compute_device)
    translation_model.eval()

    forced_target_token_id = translation_tokenizer.convert_tokens_to_ids(target_language_code)
    translated_outputs: list[str] = []

    for batch_start_index in range(0, len(source_texts), batch_size):
        current_batch_texts = source_texts[batch_start_index : batch_start_index + batch_size]
        tokenized_inputs = translation_tokenizer(
            current_batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=256,
        ).to(compute_device)

        with torch.inference_mode():
            generated_token_ids = translation_model.generate(
                **tokenized_inputs,
                forced_bos_token_id=forced_target_token_id,
                max_new_tokens=max_new_tokens,
                num_beams=4,
                no_repeat_ngram_size=2,
                repetition_penalty=1.2,
            )

        decoded_batch = translation_tokenizer.batch_decode(
            generated_token_ids,
            skip_special_tokens=True,
        )
        translated_outputs.extend([decoded_text.strip() for decoded_text in decoded_batch])

    del translation_model
    del translation_tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return translated_outputs