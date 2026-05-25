"""
Binary type splitter.

Separates the Gaia NSS dataset by nss_solution_type into physically
coherent subsets before type-specific preprocessing.

Designed for large datasets (~4M rows) via chunked reading.

Output files:
    data/separated/sb1.csv
    data/separated/astrospectrosb1.csv
    data/separated/eclipsing_binary.csv
    data/separated/orbital.csv
    data/separated/orbital_alternative.csv
"""

import os
import pandas as pd
from pathlib import Path
import logging
from utils.logging_utils import get_logger

logger = get_logger(__name__)

# Column name in Gaia NSS dataset
SOLUTION_TYPE_COLUMN = "nss_solution_type"

# Mapping from solution type string to output filename stem
TYPE_TO_FILE = {
    "SB1": "sb1",
    "AstroSpectroSB1": "astrospectrosb1",
    "EclipsingBinary": "eclipsing_binary",
    "Orbital": "orbital",
    "OrbitalAlternative": "orbital_alternative",
}

# Chunk size for reading large CSVs (tune for available RAM)
DEFAULT_CHUNK_SIZE = 100_000


def split_binary_types(
    input_path: str,
    output_dir: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> dict:
    """
    Split Gaia NSS CSV into per-type files using chunked reading.

    Parameters
    ----------
    input_path : str
        Path to raw Gaia NSS CSV (e.g. data/raw/gaia_nss.csv).
    output_dir : str
        Directory for output split files (e.g. data/separated/).
    chunk_size : int
        Rows per chunk for memory-efficient processing.

    Returns
    -------
    dict
        Row counts per type: {type_name: count}
    """
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    # Initialize output file handles and row counters
    file_handles = {}
    row_counts = {t: 0 for t in TYPE_TO_FILE}
    unknown_count = 0
    header_written = {t: False for t in TYPE_TO_FILE}

    logger.info(f"Splitting {input_path} by binary solution type...")
    logger.info(f"Chunk size: {chunk_size:,} rows")

    total_rows = 0
    chunk_num = 0

    for chunk in pd.read_csv(input_path, chunksize=chunk_size, low_memory=False):
        chunk_num += 1
        total_rows += len(chunk)
        logger.debug(f"Processing chunk {chunk_num} ({len(chunk):,} rows, total {total_rows:,})")

        if SOLUTION_TYPE_COLUMN not in chunk.columns:
            raise ValueError(
                f"Column '{SOLUTION_TYPE_COLUMN}' not found in dataset. "
                f"Available columns: {list(chunk.columns)}"
            )

        for type_name, file_stem in TYPE_TO_FILE.items():
            subset = chunk[chunk[SOLUTION_TYPE_COLUMN] == type_name].copy()

            if subset.empty:
                continue

            out_path = output_dir / f"{file_stem}.csv"
            write_header = not header_written[type_name]

            subset.to_csv(
                out_path,
                mode="a" if header_written[type_name] else "w",
                header=write_header,
                index=False,
            )
            header_written[type_name] = True
            row_counts[type_name] += len(subset)

        # Count unknowns
        known_types = set(TYPE_TO_FILE.keys())
        unknown_mask = ~chunk[SOLUTION_TYPE_COLUMN].isin(known_types)
        unknown_count += unknown_mask.sum()

    logger.info(f"Split complete. Total rows processed: {total_rows:,}")
    logger.info(f"Unknown/unrecognized types: {unknown_count:,}")

    for type_name, count in row_counts.items():
        pct = 100.0 * count / max(total_rows, 1)
        logger.info(f"  {type_name:<22}: {count:>10,} rows ({pct:.1f}%)")

    return row_counts


def verify_split(output_dir: str) -> None:
    """
    Verify that all expected split files exist and report row counts.

    Parameters
    ----------
    output_dir : str
        Directory containing split files.
    """
    output_dir = Path(output_dir)
    logger.info("Verifying split files...")

    for type_name, file_stem in TYPE_TO_FILE.items():
        out_path = output_dir / f"{file_stem}.csv"
        if out_path.exists():
            df = pd.read_csv(out_path, nrows=0)  # Just get header
            n = sum(1 for _ in open(out_path)) - 1  # Fast line count
            logger.info(f"  {file_stem}.csv: {n:,} rows, {len(df.columns)} columns")
        else:
            logger.warning(f"  {file_stem}.csv: NOT FOUND (may be absent from dataset)")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Split Gaia NSS binary dataset by type.")
    parser.add_argument("--input", default="data/raw/gaia_nss_5000.csv")
    parser.add_argument("--output-dir", default="data/separated/")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    args = parser.parse_args()

    counts = split_binary_types(args.input, args.output_dir, args.chunk_size)
    verify_split(args.output_dir)