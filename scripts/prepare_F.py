#!/usr/bin/env python3
import argparse
import json
import os
import sys
from typing import List, Tuple

import numpy as np
import pandas as pd


BARCODE_CANDIDATES = ["barcode", "barcodes", "bc", "id"]
GENOTYPE_CANDIDATES = ["genotype", "mut", "allele"]
NEUTRAL_BARCODES = [463, 499, 517, 526, 559, 561, 638, 713, 717, 765, 512, 6265]


def detect_columns(df: pd.DataFrame) -> Tuple[str, str, List[str]]:
    cols_lower = {c.lower(): c for c in df.columns}

    # Detect barcode
    barcode_col = None
    for candidate in BARCODE_CANDIDATES:
        if candidate in cols_lower:
            barcode_col = cols_lower[candidate]
            break
    if barcode_col is None:
        raise ValueError(
            f"Could not detect barcode column. Tried: {BARCODE_CANDIDATES} in {list(df.columns)}"
        )

    # Detect genotype
    genotype_col = None
    for candidate in GENOTYPE_CANDIDATES:
        if candidate in cols_lower:
            genotype_col = cols_lower[candidate]
            break
    if genotype_col is None:
        raise ValueError(
            f"Could not detect genotype column. Tried: {GENOTYPE_CANDIDATES} in {list(df.columns)}"
        )

    # Fitness columns: remaining numeric columns (expect 12)
    fitness_cols: List[str] = []
    for c in df.columns:
        if c == barcode_col or c == genotype_col:
            continue
        s = df[c]
        # Try to coerce to numeric; accept columns where all non-null values are numeric
        coerced = pd.to_numeric(s, errors="coerce")
        nonnull = s.notna().sum()
        if nonnull == 0:
            continue
        if coerced.notna().sum() == nonnull:
            fitness_cols.append(c)

    if len(fitness_cols) != 12:
        raise ValueError(
            f"Expected 12 fitness columns, detected {len(fitness_cols)}: {fitness_cols}"
        )

    return barcode_col, genotype_col, fitness_cols


def normalize_barcode_types(s: pd.Series) -> Tuple[pd.Series, pd.Series]:
    """Return (as_is, as_int) where as_int may contain NaN for non-convertible."""
    # Preserve original
    as_is = s.copy()
    # Strip whitespace
    as_is = as_is.astype(str).str.strip()
    # Try convert to int
    try:
        as_int = pd.to_numeric(as_is, errors="coerce").astype("Int64")
    except Exception:
        as_int = pd.Series([pd.NA] * len(as_is), index=as_is.index, dtype="Int64")
    return as_is, as_int


def remove_neutral_controls(df: pd.DataFrame, barcode_col: str) -> Tuple[pd.DataFrame, int]:
    b_as_is, b_as_int = normalize_barcode_types(df[barcode_col])
    neutrals_int = set(int(x) for x in NEUTRAL_BARCODES)
    neutrals_str = set(str(x) for x in NEUTRAL_BARCODES)

    # Determine which barcodes are present
    present_int = set(int(x) for x in b_as_int.dropna().astype(int).tolist())
    present_str = set(b_as_is.tolist())

    missing = [x for x in NEUTRAL_BARCODES if (x not in present_int and str(x) not in present_str)]
    if missing:
        raise ValueError(f"Not all neutral controls found. Missing: {missing}")

    mask_neutral = b_as_int.astype(object).isin(list(neutrals_int)) | b_as_is.isin(list(neutrals_str))
    removed_count = int(mask_neutral.sum())
    df_filtered = df.loc[~mask_neutral].copy()
    return df_filtered, removed_count


def main():
    parser = argparse.ArgumentParser(description="Prepare SSD input matrix F from raw CSV.")
    parser.add_argument(
        "--input",
        default="data/inputnotnormkara.csv",
        help="Path to input CSV (default: data/inputnotnormkara.csv)",
    )
    args = parser.parse_args()

    input_path = args.input
    if not os.path.exists(input_path):
        print(f"ERROR: Input file not found: {input_path}", file=sys.stderr)
        sys.exit(1)

    # Read CSV
    df = pd.read_csv(input_path)

    # Detect columns
    barcode_col, genotype_col, fitness_cols = detect_columns(df)

    # Print detection summary
    print("Detected columns:")
    print(f"- barcode: {barcode_col}")
    print(f"- genotype: {genotype_col}")
    print(f"- fitness (12): {fitness_cols}")

    # Remove neutral controls
    df_filtered, removed_count = remove_neutral_controls(df, barcode_col)
    if removed_count != 12:
        print(
            f"ERROR: Expected to remove exactly 12 neutral controls, removed {removed_count}.",
            file=sys.stderr,
        )
        sys.exit(1)

    # Prepare processed directory
    out_dir = os.path.join("data", "processed")
    os.makedirs(out_dir, exist_ok=True)

    # Build genotype metadata, set barcode as index
    b_as_is, b_as_int = normalize_barcode_types(df_filtered[barcode_col])
    # If all convertible to int, use ints; else use strings
    if b_as_int.isna().sum() == 0:
        barcode_index = b_as_int.astype(int).astype(str)  # keep as string labels for consistency
    else:
        barcode_index = b_as_is.astype(str)

    df_filtered = df_filtered.copy()
    df_filtered.index = barcode_index
    df_filtered.index.name = "barcode"

    # Save genotype metadata
    genotype_metadata = df_filtered[[genotype_col]].rename(columns={genotype_col: "genotype"})
    genotype_meta_path = os.path.join(out_dir, "genotype_metadata.csv")
    genotype_metadata.to_csv(genotype_meta_path)

    # Fitness matrix loci_by_pheno (rows: loci/barcodes, cols: phenotypes)
    adaptive_df = df_filtered[[genotype_col] + fitness_cols].copy()
    adaptive_df_path = os.path.join(out_dir, "adaptive_df.csv")
    adaptive_df.to_csv(adaptive_df_path)

    fitness_df = df_filtered[fitness_cols].apply(pd.to_numeric, errors="coerce")
    loci_by_pheno = fitness_df.to_numpy(dtype=float)  # shape: (n_loci, 12)

    # Transpose to F_unnormalized (12 x n_loci)
    F_unnormalized = loci_by_pheno.T

    # Verify finiteness
    if not np.isfinite(F_unnormalized).all():
        print("ERROR: Non-finite values detected in F_unnormalized.", file=sys.stderr)
        sys.exit(1)

    # Compute global sigma
    sigma = float(np.std(F_unnormalized))
    if not np.isfinite(sigma) or abs(sigma) <= 1e-12:
        print(f"ERROR: Global sigma is ~0 or non-finite: {sigma}", file=sys.stderr)
        sys.exit(1)

    # Normalize
    F_final = F_unnormalized / sigma

    # Save outputs
    F_unnorm_csv_path = os.path.join(out_dir, "F_unnormalized.csv")
    F_final_csv_path = os.path.join(out_dir, "F_final.csv")
    F_final_npy_path = os.path.join(out_dir, "F_final.npy")
    names_json_path = os.path.join(out_dir, "names.json")

    # Row/col names
    row_names = fitness_cols  # 12 phenotypes
    col_names = df_filtered.index.astype(str).tolist()  # barcodes in order

    # Save CSVs with headers
    F_unnorm_df = pd.DataFrame(F_unnormalized, index=row_names, columns=col_names)
    F_final_df = pd.DataFrame(F_final, index=row_names, columns=col_names)
    F_unnorm_df.to_csv(F_unnorm_csv_path)
    F_final_df.to_csv(F_final_csv_path)

    # Save NPY
    np.save(F_final_npy_path, F_final)

    # Save names.json
    with open(names_json_path, "w") as f:
        json.dump({"rows": row_names, "cols": col_names}, f, indent=2)

    # Report
    print("Processing complete:")
    print(f"- Input rows: {len(df)}")
    print(f"- Neutral removed: {removed_count}")
    print(f"- Remaining rows (loci): {F_unnormalized.shape[1]}")
    print(f"- Phenotypes detected (12): {row_names}")
    print(f"- F_unnormalized shape: {F_unnormalized.shape}")
    print(f"- F_final shape: {F_final.shape}")
    print(f"- Global sigma: {sigma:.6g}")
    print("Outputs:")
    print(f"- {adaptive_df_path}")
    print(f"- {genotype_meta_path}")
    print(f"- {F_unnorm_csv_path}")
    print(f"- {F_final_csv_path}")
    print(f"- {F_final_npy_path}")
    print(f"- {names_json_path}")


if __name__ == "__main__":
    main()

