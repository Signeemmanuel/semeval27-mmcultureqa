import argparse
import csv
import gc
import math
import os
import random
import time
import bitsandbytes as bnb
import matplotlib.pyplot as plt
import pyarrow.parquet as pyarrow_parquet
import torch
from PIL import Image
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    BitsAndBytesConfig,
    get_cosine_schedule_with_warmup,
)

DEFAULT_BASE_MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"

TRACK_TRAINING_CONFIGS = {
    "en": {
        "region_name": "mena",
        "instruction": (
            "The image depicts a cultural or everyday scene from the Middle East and North Africa (MENA) region. "
            "Answer the question about the image in English concisely in one complete sentence. "
            "Give only the direct answer without unnecessary preamble."
        ),
    },
    "ha": {
        "region_name": "nigeria",
        "instruction": (
            "Answer the question about the Nigerian cultural image in Hausa only. "
            "Be concise (1 to 4 words). Do not add explanations."
        ),
    },
}


def parse_command_line_arguments() -> argparse.Namespace:
    argument_parser = argparse.ArgumentParser(description="Full-Dataset 4-bit QLoRA Fine-Tuning for MMCultureQA")
    argument_parser.add_argument("--track", required=True, choices=["en", "ha"])
    argument_parser.add_argument("--media-root", default=os.path.expanduser("~/mmcqa"))
    argument_parser.add_argument("--model-id", default=DEFAULT_BASE_MODEL_ID)
    argument_parser.add_argument("--output-dir", default=None)
    argument_parser.add_argument("--epochs", type=int, default=2)
    argument_parser.add_argument("--learning-rate", type=float, default=1e-4)
    argument_parser.add_argument("--lora-rank", type=int, default=32)
    argument_parser.add_argument("--lora-alpha", type=int, default=64)
    argument_parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    argument_parser.add_argument("--max-image-side", type=int, default=512)
    argument_parser.add_argument("--val-samples", type=int, default=200)
    argument_parser.add_argument("--seed", type=int, default=42)
    return argument_parser.parse_args()


def build_supervised_sample_tensors(
    multimodal_processor: AutoProcessor,
    input_image: Image.Image,
    instruction_text: str,
    question_text: str,
    target_answer_text: str,
    compute_device: torch.device,
) -> tuple[dict, torch.Tensor]:
    user_messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": input_image},
                {"type": "text", "text": f"{instruction_text}\nQuestion: {question_text}"},
            ],
        }
    ]
    full_conversation_messages = user_messages + [
        {
            "role": "assistant",
            "content": [{"type": "text", "text": target_answer_text}],
        }
    ]

    prompt_only_inputs = multimodal_processor.apply_chat_template(
        user_messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    prompt_token_length = prompt_only_inputs["input_ids"].shape[1]

    full_inputs = multimodal_processor.apply_chat_template(
        full_conversation_messages,
        tokenize=True,
        add_generation_prompt=False,
        return_dict=True,
        return_tensors="pt",
    )
    full_inputs.pop("token_type_ids", None)

    labels_tensor = full_inputs["input_ids"].clone()
    mask_cutoff = min(prompt_token_length, labels_tensor.shape[1] - 1)
    labels_tensor[:, :mask_cutoff] = -100

    full_inputs = {
        tensor_key: tensor_value.to(compute_device) if torch.is_tensor(tensor_value) else tensor_value
        for tensor_key, tensor_value in full_inputs.items()
    }
    labels_tensor = labels_tensor.to(compute_device)
    return full_inputs, labels_tensor


@torch.inference_mode()
def evaluate_validation_loss(
    peft_model,
    multimodal_processor: AutoProcessor,
    validation_rows: list[dict],
    media_root_directory: str,
    instruction_text: str,
    max_image_side: int,
) -> float:
    peft_model.eval()
    total_loss = 0.0
    for row in validation_rows:
        image_path = os.path.join(media_root_directory, row["image"])
        with Image.open(image_path) as raw_image:
            loaded_image = raw_image.convert("RGB")
        loaded_image.thumbnail((max_image_side, max_image_side))

        model_inputs, labels_tensor = build_supervised_sample_tensors(
            multimodal_processor=multimodal_processor,
            input_image=loaded_image,
            instruction_text=instruction_text,
            question_text=str(row["question"]),
            target_answer_text=str(row["answer"]),
            compute_device=peft_model.device,
        )
        outputs = peft_model(**model_inputs, labels=labels_tensor)
        total_loss += outputs.loss.item()
        del model_inputs, labels_tensor, outputs
    peft_model.train()
    return total_loss / max(1, len(validation_rows))


def save_loss_curve_pdf(
    train_records: list[tuple[int, float]],
    val_records: list[tuple[int, float]],
    track_code: str,
    output_pdf_path: str,
) -> None:
    if not train_records:
        return
    os.makedirs(os.path.dirname(output_pdf_path), exist_ok=True)
    plt.figure(figsize=(8.5, 4.5))
    plt.plot(
        [record[0] for record in train_records],
        [record[1] for record in train_records],
        linewidth=1.5,
        label="Train Loss",
        color="#1f77b4",
    )
    if val_records:
        plt.plot(
            [record[0] for record in val_records],
            [record[1] for record in val_records],
            marker="o",
            linewidth=2.0,
            label="Dev Validation Loss",
            color="#d62728",
        )
    plt.xlabel("Optimizer Step")
    plt.ylabel("Cross-Entropy Loss")
    plt.title(f"Full-Dataset QLoRA Training & Validation Loss ({track_code.upper()})")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.savefig(output_pdf_path, format="pdf", bbox_inches="tight")
    plt.close()
    print(f"Saved training loss PDF -> {output_pdf_path}")


def main() -> None:
    arguments = parse_command_line_arguments()
    random.seed(arguments.seed)
    torch.manual_seed(arguments.seed)

    track_config = TRACK_TRAINING_CONFIGS[arguments.track]
    region_name = track_config["region_name"]
    instruction_text = track_config["instruction"]

    train_parquet_path = os.path.join(
        arguments.media_root, "rows", f"qa_{region_name}_train_{arguments.track}.parquet"
    )
    dev_parquet_path = os.path.join(
        arguments.media_root, "rows", f"qa_{region_name}_dev_{arguments.track}.parquet"
    )

    training_rows = pyarrow_parquet.read_table(train_parquet_path).to_pylist()
    validation_rows = pyarrow_parquet.read_table(dev_parquet_path).to_pylist()[: arguments.val_samples]

    output_base_dir = arguments.output_dir or f"checkpoints/qwen3vl8b_{arguments.track}_qlora_full"
    best_adapter_dir = os.path.join(output_base_dir, "best")
    os.makedirs(best_adapter_dir, exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    print(
        f"[Full QLoRA - {arguments.track.upper()}] Train rows={len(training_rows)} | "
        f"Val rows={len(validation_rows)} | Epochs={arguments.epochs} | Rank={arguments.lora_rank}"
    )

    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )

    multimodal_processor = AutoProcessor.from_pretrained(arguments.model_id)
    base_model = AutoModelForImageTextToText.from_pretrained(
        arguments.model_id,
        torch_dtype=compute_dtype,
        quantization_config=quantization_config,
        device_map="auto",
    )
    base_model.config.use_cache = False
    base_model = prepare_model_for_kbit_training(
        base_model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )

    lora_configuration = LoraConfig(
        r=arguments.lora_rank,
        lora_alpha=arguments.lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(base_model, lora_configuration)
    peft_model.enable_input_require_grads()
    peft_model.print_trainable_parameters()
    peft_model.train()

    optimizer = bnb.optim.PagedAdamW8bit(
        peft_model.parameters(),
        lr=arguments.learning_rate,
        weight_decay=0.01,
    )
    total_optimizer_steps = max(
        1,
        math.ceil(len(training_rows) * arguments.epochs / arguments.gradient_accumulation_steps),
    )
    warmup_steps = max(1, int(0.03 * total_optimizer_steps))
    lr_scheduler = get_cosine_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_optimizer_steps,
    )

    loss_log_csv_path = f"logs/qlora_full_{arguments.track}_training_log.csv"
    train_loss_history: list[tuple[int, float]] = []
    val_loss_history: list[tuple[int, float]] = []
    best_val_loss = float("inf")
    accumulated_loss = 0.0
    optimizer_step_count = 0
    start_timestamp = time.time()

    with open(loss_log_csv_path, "w", encoding="utf-8", newline="") as csv_file_handle:
        csv_writer = csv.writer(csv_file_handle)
        csv_writer.writerow(["epoch", "optimizer_step", "train_loss", "val_loss", "elapsed_minutes"])

        for epoch_index in range(arguments.epochs):
            random.shuffle(training_rows)
            for sample_index, row in enumerate(training_rows, start=1):
                image_path = os.path.join(arguments.media_root, row["image"])
                with Image.open(image_path) as raw_image:
                    loaded_image = raw_image.convert("RGB")
                loaded_image.thumbnail((arguments.max_image_side, arguments.max_image_side))

                model_inputs, labels_tensor = build_supervised_sample_tensors(
                    multimodal_processor=multimodal_processor,
                    input_image=loaded_image,
                    instruction_text=instruction_text,
                    question_text=str(row["question"]),
                    target_answer_text=str(row["answer"]),
                    compute_device=peft_model.device,
                )

                outputs = peft_model(**model_inputs, labels=labels_tensor)
                scaled_loss = outputs.loss / arguments.gradient_accumulation_steps
                scaled_loss.backward()
                accumulated_loss += outputs.loss.item()
                del model_inputs, labels_tensor, outputs, scaled_loss

                if (
                    sample_index % arguments.gradient_accumulation_steps == 0
                    or sample_index == len(training_rows)
                ):
                    torch.nn.utils.clip_grad_norm_(peft_model.parameters(), max_norm=1.0)
                    optimizer.step()
                    lr_scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

                    optimizer_step_count += 1
                    steps_in_window = (
                        arguments.gradient_accumulation_steps
                        if sample_index % arguments.gradient_accumulation_steps == 0
                        else sample_index % arguments.gradient_accumulation_steps
                    )
                    mean_window_loss = accumulated_loss / steps_in_window
                    accumulated_loss = 0.0
                    elapsed_minutes = (time.time() - start_timestamp) / 60.0

                    train_loss_history.append((optimizer_step_count, mean_window_loss))
                    csv_writer.writerow([epoch_index + 1, optimizer_step_count, f"{mean_window_loss:.4f}", "", f"{elapsed_minutes:.2f}"])
                    csv_file_handle.flush()

                    if optimizer_step_count % 25 == 0 or sample_index == len(training_rows):
                        print(
                            f"[{arguments.track.upper()}] Epoch {epoch_index + 1}/{arguments.epochs} | "
                            f"Step {optimizer_step_count}/{total_optimizer_steps} | "
                            f"Train Loss: {mean_window_loss:.4f} | Elapsed: {elapsed_minutes:.1f} min",
                            flush=True,
                        )
                    if optimizer_step_count % 250 == 0:
                        latest_dir = os.path.join(output_base_dir, "latest")
                        os.makedirs(latest_dir, exist_ok=True)
                        peft_model.save_pretrained(latest_dir)
                        gc.collect()
                        torch.cuda.empty_cache()

            # End-of-epoch validation + checkpointing
            val_loss = evaluate_validation_loss(
                peft_model=peft_model,
                multimodal_processor=multimodal_processor,
                validation_rows=validation_rows,
                media_root_directory=arguments.media_root,
                instruction_text=instruction_text,
                max_image_side=arguments.max_image_side,
            )
            val_loss_history.append((optimizer_step_count, val_loss))
            elapsed_minutes = (time.time() - start_timestamp) / 60.0
            csv_writer.writerow([epoch_index + 1, optimizer_step_count, "", f"{val_loss:.4f}", f"{elapsed_minutes:.2f}"])
            csv_file_handle.flush()
            print(f"==> End of Epoch {epoch_index + 1}: Dev Val Loss = {val_loss:.4f} (Best = {best_val_loss:.4f})", flush=True)

            epoch_dir = os.path.join(output_base_dir, f"epoch_{epoch_index + 1}")
            os.makedirs(epoch_dir, exist_ok=True)
            peft_model.save_pretrained(epoch_dir)
            multimodal_processor.save_pretrained(epoch_dir)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                peft_model.save_pretrained(best_adapter_dir)
                multimodal_processor.save_pretrained(best_adapter_dir)
                print(f"    [NEW BEST] Saved adapter -> {best_adapter_dir}", flush=True)

    save_loss_curve_pdf(
        train_loss_history,
        val_loss_history,
        arguments.track,
        f"figures/qlora_full_{arguments.track}_loss_curve.pdf",
    )


if __name__ == "__main__":
    main()
