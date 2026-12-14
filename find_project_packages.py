
import ast
import json
import os
import sys
from pathlib import Path


# Project directory: the folder containing this script
PROJECT_ROOT = Path(__file__).resolve().parent

# Folders that should not be scanned
EXCLUDED_DIRS = {
    ".git",
    ".venv",
    "venv",
    "env",
    "__pycache__",
    "node_modules",
    "build",
    "dist",
    ".idea",
    ".pytest_cache",
}

# Standard-library modules in Python 3.12
STANDARD_LIBRARY = set(sys.stdlib_module_names)


def find_python_files(root):
    """Find all Python files while skipping excluded directories."""
    for current_root, directories, files in os.walk(root):
        directories[:] = [
            directory
            for directory in directories
            if directory not in EXCLUDED_DIRS
        ]

        for filename in files:
            if filename.endswith(".py"):
                yield Path(current_root) / filename


def extract_imports(file_path):
    """Extract top-level package names from Python imports."""
    imported_packages = set()

    try:
        source = file_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(file_path))
    except (SyntaxError, UnicodeDecodeError, OSError) as error:
        print(f"Could not process {file_path}: {error}")
        return imported_packages

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_packages.add(alias.name.split(".")[0])

        elif isinstance(node, ast.ImportFrom):
            # Ignore relative imports from your own project
            if node.level == 0 and node.module:
                imported_packages.add(node.module.split(".")[0])

    return imported_packages


def main():
    all_imports = set()
    scanned_files = 0

    for file_path in find_python_files(PROJECT_ROOT):
        # Do not scan this script itself
        if file_path.resolve() == Path(__file__).resolve():
            continue

        scanned_files += 1
        all_imports.update(extract_imports(file_path))

    # Separate standard-library imports from external imports
    standard_library = sorted(
        package for package in all_imports
        if package in STANDARD_LIBRARY
    )

    external_packages = sorted(
        package for package in all_imports
        if package not in STANDARD_LIBRARY
    )

    results = {
        "project_root": str(PROJECT_ROOT),
        "python_files_scanned": scanned_files,
        "standard_library_modules": standard_library,
        "external_imports": external_packages,
        "all_imports": sorted(all_imports),
    }

    output_file = PROJECT_ROOT / "project_packages.json"
    output_file.write_text(
        json.dumps(results, indent=4),
        encoding="utf-8",
    )

    requirements_file = PROJECT_ROOT / "detected_packages.txt"
    requirements_file.write_text(
        "\n".join(external_packages) + "\n",
        encoding="utf-8",
    )

    print(f"Python files scanned: {scanned_files}")
    print(f"Total imports found: {len(all_imports)}")
    print(f"External imports found: {len(external_packages)}")
    print(f"\nDetected packages:")
    for package in external_packages:
        print(f"  - {package}")

    print(f"\nCreated:")
    print(f"  {output_file}")
    print(f"  {requirements_file}")


if __name__ == "__main__":
    main()