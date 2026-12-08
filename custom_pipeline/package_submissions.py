import os
import subprocess
import sys
import zipfile


def validate_and_package_submission(
    prediction_jsonl_path: str,
    ids_parquet_path: str,
    track_code: str,
    output_zip_path: str,
) -> None:
    if not os.path.exists(prediction_jsonl_path):
        print(f"[SKIP] Missing prediction file: {prediction_jsonl_path}")
        return

    print(f"\n=== Packaging {output_zip_path} ===")
    with zipfile.ZipFile(output_zip_path, "w", zipfile.ZIP_DEFLATED) as zip_archive_handle:
        zip_archive_handle.write(prediction_jsonl_path, arcname="prediction.jsonl")

    # Validate the generated .zip directly with the official EvalAI format checker
    validation_command = [
        sys.executable,
        "format_checker/check_format.py",
        "--pred",
        output_zip_path,
        "--lang",
        track_code,
        "--ids",
        ids_parquet_path,
    ]
    subprocess.run(validation_command, check=True)
    print(f"[READY FOR EVALAI] {output_zip_path}")


if __name__ == "__main__":
    media_root_directory = os.path.expanduser("~/mmcqa")
    submission_targets = [
        (
            "outputs/prediction_qa_mena_en_devtest_direct.jsonl",
            os.path.join(media_root_directory, "rows/qa_mena_devtest_en.parquet"),
            "en",
            "outputs/submit_task2_qa_en_devtest.zip",
        ),
        (
            "outputs/prediction_qa_nigeria_ha_devtest_pivot.jsonl",
            os.path.join(media_root_directory, "rows/qa_nigeria_devtest_ha.parquet"),
            "ha",
            "outputs/submit_task2_qa_ha_devtest.zip",
        ),
        (
            "outputs/prediction_sqa_mena_en_devtest_direct.jsonl",
            os.path.join(media_root_directory, "rows/sqa_mena_devtest_en.parquet"),
            "en",
            "outputs/submit_task1_sqa_en_devtest.zip",
        ),
        (
            "outputs/prediction_sqa_nigeria_ha_devtest_pivot.jsonl",
            os.path.join(media_root_directory, "rows/sqa_nigeria_devtest_ha.parquet"),
            "ha",
            "outputs/submit_task1_sqa_ha_devtest.zip",
        ),
    ]

    for jsonl_path, parquet_path, track_code, zip_path in submission_targets:
        validate_and_package_submission(jsonl_path, parquet_path, track_code, zip_path)