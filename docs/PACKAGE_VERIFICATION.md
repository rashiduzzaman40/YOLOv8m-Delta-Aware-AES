# Package verification

- Python syntax checks passed for all included scripts.
- `train.py --help` ran; no GPU training or dataset preflight was performed.
- Figure 3 and 4 scripts and reconstructed Figure 5 script executed successfully.
- Publication generator produced five earlier-style figures and seven tables.
- Consolidation from the extracted archive completed 12/12 records with warnings only.
- Regenerated method summaries and delta results matched the original numeric records within 1e-12.
- Warnings concern unavailable original data/YAML, pretrained and trained weights and one near-boundary SES seed 2026 decision in the recorded trace.
- Original final figure files were preserved after testing.
- No independent model-weight or test-inference verification, no new training, and no independent dataset screening was performed.

## Combined repository check
Both source ZIPs passed CRC checks. All 12 screened metadata/CSV epoch counts match the reported results; 12 historical records remain segregated in archive/pre_screening. Six original screening scripts and unchanged training-label figure were added. Python syntax parsed successfully. The merge does not independently rerun the audits, train models or compare weights. Figure output paths were redirected to regenerated_figures to preserve supplied artwork.

Merged-package smoke test: `generate_figures.py` and `consolidate_screened_experiments.py --root evidence/runs --out regenerated_results` both returned exit status 0. All five replay values matched the documented settings. Consolidation warns about unavailable original local datasets and weights; no independent inference performed. Test-generated files were removed before packing.
