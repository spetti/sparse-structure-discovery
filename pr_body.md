Detected columns:
- barcode: barcode
- genotype: genotype
- fitness (12): ['DMSO', 'High Flu', 'High Rad', 'HRHF', 'HRLF', 'Low Flu', 'Low Rad', 'LRHF', 'LRLF', 'Med Flu', 'Med Rad', 'No Drug']

Processing complete:
- Input rows: 774
- Neutral removed: 12
- Remaining rows (loci): 762
- Phenotypes detected (12): ['DMSO', 'High Flu', 'High Rad', 'HRHF', 'HRLF', 'Low Flu', 'Low Rad', 'LRHF', 'LRLF', 'Med Flu', 'Med Rad', 'No Drug']
- F_unnormalized shape: (12, 762)
- F_final shape: (12, 762)
- Global sigma: 0.758724

Outputs:
- data/processed/adaptive_df.csv
- data/processed/genotype_metadata.csv
- data/processed/F_unnormalized.csv
- data/processed/F_final.csv
- data/processed/F_final.npy
- data/processed/names.json

Checklist:
- [ ] F_final.npy exists
- [ ] names.json present
- [ ] adaptive_df rows = 762
- [ ] phenotypes = 12 (['DMSO', 'High Flu', 'High Rad', 'HRHF', 'HRLF', 'Low Flu', 'Low Rad', 'LRHF', 'LRLF', 'Med Flu', 'Med Rad', 'No Drug'])
