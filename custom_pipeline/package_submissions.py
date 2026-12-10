import os
import subprocess
import sys
import zipfile


def select_first_existing_file(candidate_paths: list[str]) -> str | None:
    for candidate_path in candidate_paths:
        if os.path.exists(candidate_path):
            return candidate_path
    return None


def validate_and_package_submission(
    prediction_jsonl_path: str | None,
    ids_parquet_path: str,
    track_code: str,
    output_zip_path: str,
) -> None:
    if prediction_jsonl_path is None:
        print(f"[SKIP] No prediction file found for {output_zip_path}")
        return

    print(f"\n=== Packaging {prediction_jsonl_path} -> {output_zip_path} ===")
    with zipfile.ZipFile(output_zip_path, "w", zipfile.ZIP_DEFLATED) as zip_archive_handle:
        zip_archive_handle.write(prediction_jsonl_path, arcname="prediction.jsonl")

    subprocess.run(
        [
            sys.executable,
            "format_checker/check_format.py",
            "--pred",
            output_zip_path,
            "--lang",
            track_code,
            "--ids",
            ids_parquet_path,
        ],
        check=True,
    )
    print(f"[READY FOR EVALAI] {output_zip_path}")


if __name__ == "__main__":
    media_root_directory = os.path.expanduser("~/mmcqa")
    submission_targets = [
        (
            select_first_existing_file([
                "outputs/prediction_qa_mena_en_devtest_qlora_full.jsonl",
                "outputs/prediction_qa_mena_en_devtest_direct.jsonl",
            ]),
            os.path.join(media_root_directory, "rows/qa_mena_devtest_en.parquet"),
            "en",
            "outputs/submit_task2_qa_en_devtest.zip",
        ),
        (
            select_first_existing_file([
                "outputs/prediction_qa_nigeria_ha_devtest_qlora_full.jsonl",
                "outputs/prediction_qa_nigeria_ha_devtest_qlora.jsonl",
            ]),
            os.path.join(media_root_directory, "rows/qa_nigeria_devtest_ha.parquet"),
            "ha",
            "outputs/submit_task2_qa_ha_devtest.zip",
        ),
        (
            select_first_existing_file([
                "outputs/prediction_sqa_mena_en_devtest_qlora_full.jsonl",
                "outputs/prediction_sqa_mena_en_devtest_direct.jsonl",
            ]),
            os.path.join(media_root_directory, "rows/sqa_mena_devtest_en.parquet"),
            "en",
            "outputs/submit_task1_sqa_en_devtest.zip",
        ),
        (
            select_first_existing_file([
                "outputs/prediction_sqa_nigeria_ha_devtest_qlora_full.jsonl",
                "outputs/prediction_sqa_nigeria_ha_devtest_qlora.jsonl",
            ]),
            os.path.join(media_root_directory, "rows/sqa_nigeria_devtest_ha.parquet"),
            "ha",
            "outputs/submit_task1_sqa_ha_devtest.zip",
        ),
    ]

    for jsonl_path, parquet_path, track_code, zip_path in submission_targets:
        validate_and_package_submission(jsonl_path, parquet_path, track_code, zip_path)
