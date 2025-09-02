Run
- Use: `python3 scripts/prepare_F.py --input data/inputnotnormkara.csv`
- Or via helper: `bash -lc 'python3 scripts/prepare_F.py --input data/inputnotnormkara.csv'`
- A simple wrapper is also provided: `bash scripts/cli.sh` (uses `python`)

Verify
- Execute the script as above. On success, confirm the file exists:
  - `data/processed/F_final.npy`
- The script prints a concise report including: number of neutral controls removed, detected phenotype names, sigma value, matrix shapes, and output paths.

Notes
- The script auto-detects `barcode`, `genotype`, and 12 numeric phenotype columns.
- It removes the 12 neutral control barcodes and aborts if any are missing or if sigma is ~0.
- Outputs written under `data/processed/` include:
  - `adaptive_df.csv`, `genotype_metadata.csv`, `F_unnormalized.csv`, `F_final.csv`, `F_final.npy`, and `names.json`.
