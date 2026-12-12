

Figure 1 is supplied artwork, Figure 2 is the original training-label plot, and Figures 3–5 are data-derived. Figure 5's generator is a reconstruction from recorded results and may differ slightly in layout from the final PDF.

| Figure | Supplied file |
|---|---|
| 1 | [AES workflow](figures/aes_workflow_final.pdf) |
| 2 | [Training labels](figures/labels.jpg) |
| 3 | [Validation metrics](figures/aes_validation_metrics_final.pdf) |
| 4 | [Delta sensitivity](figures/delta_sensitivity_final.pdf) |
| 5 | [Stopping epoch comparison](figures/stopping_epoch_comparison_final.pdf) |

## Retrain and independently evaluate (requires data and GPU)

Obtain the exact screened partitions and original pretrained `yolov8m.pt` from a trusted source. Adapt the paths to your machine. These commands illustrate the original Windows directory layout:

```powershell
python scripts/train.py --data "D:/Research_Program/Dataset_1_screened/data_screened.yaml" --dry-run
python scripts/train.py --data "D:/Research_Program/Dataset_1_screened/data_screened.yaml" --model "path/to/original/yolov8m.pt" --method aes --seed 42
```

The dry run checks dataset counts and label validity; it is not an image-similarity audit. Omit `--method` and `--seed` to execute all 12 runs. Use `--project` for a separate output directory. The saved `args.yaml` copies are provenance records, not direct inputs to the training CLI. The portable script adapts root resolution; the original script is preserved separately.

For independent test evaluation and checkpoint verification with trusted weights:

```powershell
python scripts/evaluate.py --weights "path/to/best.pt" --data "D:/Research_Program/Dataset_1_screened/data_screened.yaml"
python scripts/verify_best_checkpoints.py --root "path/to/original/train" --out regenerated_checkpoints
```

The evaluation helper was derived from the training script; it was not a separate original experiment. Checkpoint verification requires all 12 original `best.pt` files. Load only trusted checkpoints, especially with pickle-based loaders.

## Limitations and release status

This study evaluates two-class head/helmet detection, not complete rider association or traffic-law violation identification. Results are restricted to the evaluated dataset, hardware, configurations and three seeds. Screening reduces identified cross-partition similarity risks under the stated criteria; it does not guarantee complete independence.

The repository includes logs, original screening scripts, audit records, an exclusion manifest, environment records and final figures. It does not include the actual dataset images, full retained-image manifest, original trained weights or verified manual review decisions. The original dataset preparation scripts retain Windows paths and require the corresponding input datasets; the final audit also expects Screened Dataset 2. Further portability and independent data reconstruction testing remain necessary.

The supplied `LICENSE` contains AGPL-3.0 text; copyright-holder and coauthor release approval and licensing compatibility remain unverified. The source dataset licence is separate from the software licence. Review historical paths and metadata before public release, confirm third-party software obligations, and verify public repository access before claiming it in the manuscript. See [release checklist](docs/RELEASE_CHECKLIST.md).

## Additional Ablation and Sensitivity Analyses

Two supplementary offline replay analyses were conducted using the recorded SES validation fitness trajectories from Screened Dataset 1.

### Extended Fixed-Patience Sensitivity Analysis

Six fixed-patience settings (10, 15, 20, 22, 25, and 30 epochs) and the proposed AES strategy were evaluated across random seeds 42, 123, and 2026, resulting in 21 configuration–seed replay evaluations.

Aggressive fixed-patience settings of 10 and 15 epochs failed to retain the highest recorded validation fitness in all three seeds. Fixed-22-Δ and AES retained the recorded validation fitness peak across all three seeds.

### Component-Level Factorial Ablation

A complete 2 × 2 × 2 factorial design was evaluated to examine the individual effects of minimum-delta filtering, stopping protection, and progress-dependent patience.

The analysis comprised eight configurations and three random seeds, resulting in 24 offline replay evaluations.

| Component | Average marginal epoch reduction |
|---|---:|
| Progress-dependent patience | 6.50 |
| Minimum-delta filtering | 2.50 |
| Stopping protection | 0.00 |

### Reproducing the Additional Analyses

Run the following commands from the repository root using Python:

```bash
python scripts/fixed_patience_sensitivity.py --archive evidence/screened_dataset1_evidence.zip --out reproduced_fixed_patience

python scripts/component_ablation_analysis.py --archive evidence/screened_dataset1_evidence.zip --out reproduced_component_ablation
```

The output directories must not already exist.

The reported results are available in:

- `results/fixed_patience_analysis/`
- `results/component_ablation/`

### Interpretation

These analyses are retrospective replays of existing validation trajectories, not additional independent training experiments. They characterize estimated stopping behavior and recorded validation fitness retention but do not establish independently measured training time or held-out detection performance for the additional configurations.
