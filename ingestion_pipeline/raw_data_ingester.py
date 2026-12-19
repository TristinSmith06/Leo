
from pathlib import Path
import pymupdf
import shutil


def parse_raw_data(input_dir: str) -> None:
    """
    Recursively process PDF, MD, and TXT files from a directory
    sibling to this script.

    Extracted text files are saved flat in a sibling directory
    named 'raw_data_parsed'. Duplicate filenames receive numeric
    suffixes to prevent overwriting.

    The output directory is wiped before each run.
    """

    script_dir = Path(__file__).resolve().parent
    root_dir = script_dir / input_dir

    if not root_dir.is_dir():
        raise FileNotFoundError(
            f"Input directory not found: {root_dir}"
        )

    output_dir = script_dir / "raw_data_parsed"

    # Clear existing output directory.
    if output_dir.exists():
        shutil.rmtree(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    supported_extensions = {".pdf", ".md", ".txt"}

    def get_unique_path(path: Path) -> Path:
        """Append a number to the filename if it already exists."""

        if not path.exists():
            return path

        counter = 1

        while True:
            new_path = path.with_name(
                f"{path.stem}_{counter}{path.suffix}"
            )

            if not new_path.exists():
                return new_path

            counter += 1

    for file_path in root_dir.rglob("*"):

        if not file_path.is_file():
            continue

        if file_path.suffix.lower() not in supported_extensions:
            continue

        try:
            # Extract text.
            if file_path.suffix.lower() == ".pdf":
                with pymupdf.open(file_path) as pdf:
                    text = "\n".join(
                        page.get_text() for page in pdf
                    )
            else:
                text = file_path.read_text(encoding="utf-8")

            # Add YAML frontmatter.
            frontmatter = (
                f"---\n"
                f"source: {file_path.name}\n"
                f"---\n\n"
            )

            parsed_text = frontmatter + text

            # Flatten output into a single directory.
            output_file = output_dir / f"{file_path.stem}.txt"
            output_file = get_unique_path(output_file)

            output_file.write_text(
                parsed_text,
                encoding="utf-8"
            )

            print(f"Parsed: {file_path} -> {output_file.name}")

        except Exception as e:
            print(f"Error processing {file_path}: {e}")

    print(f"\nParsing complete: {output_dir}")


if __name__ == "__main__":
    parse_raw_data("raw_data")
