import argparse
import os
import zipfile
from datasets import load_dataset
from huggingface_hub import hf_hub_download, list_repo_files

HUGGINGFACE_DATASET_REPO = "QCRI/MMCQA-SemEval27"


def parse_command_line_arguments() -> argparse.Namespace:
    argument_parser = argparse.ArgumentParser(description="Download Nigeria Hausa MMCultureQA splits and media")
    argument_parser.add_argument(
        "--splits",
        nargs="+",
        default=["dev", "devtest"],
        choices=["train", "dev", "devtest"],
    )
    argument_parser.add_argument("--root", default=os.path.expanduser("~/mmcqa"))
    argument_parser.add_argument("--no-media", action="store_true")
    return argument_parser.parse_args()


def main() -> None:
    arguments = parse_command_line_arguments()
    output_root_directory = os.path.expanduser(arguments.root)
    rows_directory = os.path.join(output_root_directory, "rows")
    os.makedirs(output_root_directory, exist_ok=True)
    os.makedirs(rows_directory, exist_ok=True)

    for task_prefix in ["qa", "sqa"]:
        dataset_config_name = f"{task_prefix}_nigeria_ha"
        for split_name in arguments.splits:
            parquet_filename = f"{task_prefix}_nigeria_{split_name}_ha.parquet"
            parquet_output_path = os.path.join(rows_directory, parquet_filename)
            print(f"Downloading rows: {dataset_config_name} [{split_name}]...")
            dataset_split = load_dataset(HUGGINGFACE_DATASET_REPO, dataset_config_name, split=split_name)
            dataset_split.to_parquet(parquet_output_path)
            print(f"  Saved {len(dataset_split)} rows -> {parquet_output_path}")

    if arguments.no_media:
        return

    all_repository_files = list_repo_files(HUGGINGFACE_DATASET_REPO, repo_type="dataset")
    split_suffixes = tuple(f"_{split_name}.zip" for split_name in arguments.splits)
    matching_archives = sorted(
        repository_file
        for repository_file in all_repository_files
        if repository_file.startswith("archives/")
        and "nigeria" in repository_file
        and repository_file.endswith(split_suffixes)
    )

    print("\nMatched Hausa media archives:")
    for archive_path in matching_archives:
        print(" -", archive_path)

    for archive_path in matching_archives:
        print(f"Extracting {archive_path}...")
        local_zip_path = hf_hub_download(
            repo_id=HUGGINGFACE_DATASET_REPO,
            filename=archive_path,
            repo_type="dataset",
        )
        with zipfile.ZipFile(local_zip_path, "r") as zip_archive_handle:
            zip_archive_handle.extractall(output_root_directory)

    print("\nHausa download complete.")


if __name__ == "__main__":
    main()