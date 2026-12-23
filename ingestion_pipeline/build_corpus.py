from scraper import build_webscrape_dir
from raw_data_ingester import parse_raw_data
from tools.rag.rag_system import rebuild_database

from pathlib import Path

script_dir = Path(__file__).resolve().parent

import tempfile
import shutil
from pathlib import Path

def run_with_combined_dirs(dir1, dir2, func):
    """
    Combine two directories into a temporary directory
    and pass the resulting path to func.
    """
    dir1 = Path(dir1)
    dir2 = Path(dir2)

    with tempfile.TemporaryDirectory() as temp_dir:
        combined_dir = Path(temp_dir)

        for source_dir in (dir1, dir2):
            if not source_dir.is_dir():
                raise NotADirectoryError(source_dir)

            for item in source_dir.iterdir():
                destination = combined_dir / item.name

                if item.is_dir():
                    if destination.exists():
                        shutil.copytree(
                            item,
                            destination,
                            dirs_exist_ok=True
                        )
                    else:
                        shutil.copytree(item, destination)
                else:
                    if destination.exists():
                        raise FileExistsError(
                            f"Filename collision: {destination}"
                        )

                    shutil.copy2(item, destination)

        return func(str(combined_dir))

if __name__ == '__main__':
    build_webscrape_dir()
    parse_raw_data("raw_data")
    run_with_combined_dirs(script_dir / "raw_data_parsed", script_dir / "webscrape_result", rebuild_database)
    print("Corpus generation complete")