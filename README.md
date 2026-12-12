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
