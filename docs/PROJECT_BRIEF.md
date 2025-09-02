Methodological Context and Analysis Plan
- Objective: Apply the Sparse Structure Discovery (SSD) method (Petti et al.) to the Schmidlin et al. yeast dataset to infer a small set of latent "core processes" explaining antifungal resistance patterns across drug environments.
- Input data file: data/inputnotnormkara.csv
- Raw structure: 774 rows (barcoded lineages) × 14 columns (barcode, genotype, 12 fitness measurements)
- Neutral barcodes to remove: [463, 499, 517, 526, 559, 561, 638, 713, 717, 765, 512, 6265]
- Target matrices:
  • fitness_matrix_loci_by_pheno: (762 × 12)
  • F_unnormalized: (12 × 762) = transpose of the above
  • F_final: F_unnormalized divided by a single global standard deviation over all entries
- Notes: SSD handles column-centering internally via the b-vector; we normalize globally before rotation tests/SSD.

