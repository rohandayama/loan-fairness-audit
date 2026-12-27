"""Run the full pipeline: python run_pipeline.py

Steps are added phase by phase. Downloads and the cleaned table are cached
under data/, so re-running is quick.
"""

import argparse

from src import data, eda


def main(rebuild: bool = False) -> None:
    # 1. Download and clean
    data.download_hmda()
    df = data.load_clean(rebuild=rebuild)
    print(f"Clean table: {df.shape[0]:,} rows x {df.shape[1]} columns")

    # 2. Exploratory analysis (training split only)
    eda.run_eda(df)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true",
                        help="rebuild the cleaned table from the raw CSV")
    main(rebuild=parser.parse_args().rebuild)
