"""CLI script to run full PDF ingestion and print the extraction report."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.ingestion.ingestion_pipeline import run_ingestion


def main() -> None:
    report = run_ingestion()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
