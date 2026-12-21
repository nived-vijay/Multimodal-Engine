"""Ingest all synthetic documents in ./sample_data/ into PostgreSQL + pgvector."""

import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from tasks.workers import ingest_file_sync  # noqa: E402


def main():
    sample_dir = os.path.join(ROOT_DIR, "sample_data")
    if not os.path.isdir(sample_dir):
        print(f"Sample data directory not found: {sample_dir}")
        sys.exit(1)

    files = sorted(
        os.path.join(sample_dir, f)
        for f in os.listdir(sample_dir)
        if os.path.isfile(os.path.join(sample_dir, f)) and not f.startswith(".")
    )
    if not files:
        print("No sample files found.")
        sys.exit(1)

    total_chunks = 0
    for path in files:
        count = ingest_file_sync(path)
        print(f"Ingested {os.path.basename(path)} -> {count} chunks")
        total_chunks += count

    print(f"Done. Total indexed chunks: {total_chunks}")


if __name__ == "__main__":
    main()
