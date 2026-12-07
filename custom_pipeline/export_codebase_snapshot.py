import os

REPOSITORY_ROOT_DIRECTORY = os.path.abspath(".")
OUTPUT_SNAPSHOT_FILE_PATH = os.path.join(REPOSITORY_ROOT_DIRECTORY, "codebase_snapshot.txt")
MAXIMUM_FILE_SIZE_BYTES = 200_000  # Skip files larger than 200 KB

IGNORED_DIRECTORY_NAMES = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    "outputs",
    "mmcqa",
    "data_cache",
    "wandb",
    "huggingface",
}

ALLOWED_FILE_EXTENSIONS = {
    ".py",
    ".md",
    ".txt",
    ".yaml",
    ".yml",
    ".json",
    ".toml",
    ".sh",
    ".gitignore",
    ".bib",
}

SPECIAL_FILENAMES_TO_INCLUDE = {
    "LICENSE",
    ".gitignore",
    "requirements.txt",
    "README.md",
}


def should_include_file(file_name: str, absolute_file_path: str) -> bool:
    if os.path.abspath(absolute_file_path) == os.path.abspath(OUTPUT_SNAPSHOT_FILE_PATH):
        return False

    _, file_extension = os.path.splitext(file_name)
    is_supported_type = (
        file_extension.lower() in ALLOWED_FILE_EXTENSIONS
        or file_name in SPECIAL_FILENAMES_TO_INCLUDE
    )
    if not is_supported_type:
        return False

    file_size_bytes = os.path.getsize(absolute_file_path)
    if file_size_bytes > MAXIMUM_FILE_SIZE_BYTES:
        return False

    return True


collected_relative_paths = []

for current_directory, subdirectory_names, file_names in os.walk(REPOSITORY_ROOT_DIRECTORY):
    subdirectory_names[:] = sorted(
        subdirectory_name
        for subdirectory_name in subdirectory_names
        if subdirectory_name not in IGNORED_DIRECTORY_NAMES
    )

    for file_name in sorted(file_names):
        absolute_file_path = os.path.join(current_directory, file_name)
        if should_include_file(file_name, absolute_file_path):
            relative_file_path = os.path.relpath(absolute_file_path, REPOSITORY_ROOT_DIRECTORY)
            collected_relative_paths.append(relative_file_path)

with open(OUTPUT_SNAPSHOT_FILE_PATH, "w", encoding="utf-8") as snapshot_file_handle:
    snapshot_file_handle.write("REPOSITORY FILE TREE\n")
    snapshot_file_handle.write("=" * 80 + "\n")
    for relative_file_path in collected_relative_paths:
        snapshot_file_handle.write(f"  {relative_file_path}\n")
    snapshot_file_handle.write("\n")

    for relative_file_path in collected_relative_paths:
        absolute_file_path = os.path.join(REPOSITORY_ROOT_DIRECTORY, relative_file_path)
        snapshot_file_handle.write("=" * 80 + "\n")
        snapshot_file_handle.write(f"FILE: {relative_file_path}\n")
        snapshot_file_handle.write("=" * 80 + "\n")
        try:
            with open(absolute_file_path, "r", encoding="utf-8") as source_file_handle:
                snapshot_file_handle.write(source_file_handle.read())
        except UnicodeDecodeError:
            snapshot_file_handle.write("[SKIPPED: Non-UTF8 binary content]\n")
        snapshot_file_handle.write("\n\n")

print(
    f"Exported {len(collected_relative_paths)} files -> {OUTPUT_SNAPSHOT_FILE_PATH} "
    f"({os.path.getsize(OUTPUT_SNAPSHOT_FILE_PATH) / 1024:.1f} KB)"
)
