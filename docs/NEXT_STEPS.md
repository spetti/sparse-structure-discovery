Plan: SSD Data Prep and Factorization

1) Data prep: `scripts/prepare_F.py`
- Inputs: `data/inputnotnormkara.csv`
- Steps: remove neutrals, set barcode index, save `data/processed/adaptive_df.csv`, `data/processed/genotype_metadata.csv`.

2) Build matrices
- Construct `fitness_matrix_loci_by_pheno` (762×12) from adaptive_df fitness columns.
- Compute `F_unnormalized = fitness_matrix_loci_by_pheno.T` (12×762).

3) Global normalization
- Compute single global σ over all entries of `F_unnormalized` and form `F_final = F_unnormalized / σ`.
- Save: `data/processed/F_unnormalized.csv`, `data/processed/F_final.csv`, `data/processed/F_final.npy`, and `data/processed/names.json`.

4) Rotation tests (3–5 rotations)
- For environments: draw orthogonal `O_E` and evaluate on `O_E @ F_final`.
- For loci: draw orthogonal `O_L` and evaluate on `F_final @ O_L`.
- Average stability/metrics across rotations (store seeds/params).

5) SSD factorization grids
- Use `SSD/utils/factorizer.py:factorizer.factorize_regularized_range` with `K` chosen via SVD elbow.
- Sweep log-spaced `λ_w` and `λ_M` (e.g., `10^[−4..−2]` and `10^[−3..0]`, configurable).
- Persist best models and summaries per grid cell.

6) Outputs: parameters and components
- Save best `W, M, b` and diagnostics (R2, L2, Grassmann distance) under `results/ssd/<run_id>/`.
- Include concise plots: module usage heatmaps, explained variance, stability vs. rotation.

7) Reproducibility
- Provide a `scripts/run_ssd.py` driver (params: input path, K, λ ranges, seeds) and a README with exact commands.

8) Validation
- Sanity-check reconstructions (`W @ M + b`) vs `F_final`; confirm finiteness and expected shapes.

