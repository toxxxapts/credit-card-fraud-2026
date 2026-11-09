from __future__ import annotations

import shutil
import subprocess
import sys
import zipfile
from pathlib import Path


COMPETITION = "playground-series-s6e11"
OUTPUT_DIR = Path("data/raw")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not shutil.which("kaggle"):
        raise RuntimeError(
            "The Kaggle CLI is not available. Install requirements.txt and configure Kaggle credentials first."
        )

    command = [
        "kaggle",
        "competitions",
        "download",
        "-c",
        COMPETITION,
        "-p",
        str(OUTPUT_DIR),
    ]
    print("Running:", " ".join(command))
    completed = subprocess.run(command, check=False)
    if completed.returncode != 0:
        raise RuntimeError(
            "Kaggle download failed. Confirm that you joined the competition, accepted its rules, "
            "and configured your Kaggle API credentials."
        )

    archives = list(OUTPUT_DIR.glob("*.zip"))
    if not archives:
        print("No ZIP archive found; files may already be extracted.")
        return

    for archive in archives:
        print(f"Extracting {archive} ...")
        with zipfile.ZipFile(archive) as zip_file:
            zip_file.extractall(OUTPUT_DIR)
        archive.unlink()

    required = [OUTPUT_DIR / "train.csv", OUTPUT_DIR / "test.csv"]
    missing = [path.name for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Download finished, but required files are missing: {missing}")

    print(f"Competition data is ready in {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # concise CLI error
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
