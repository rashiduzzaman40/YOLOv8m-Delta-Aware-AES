# Delta-Aware Adaptive Early Stopping for Efficient YOLOv8m-Based Motorcycle Helmet Detection

**Authors:** Md Rashiduzzaman, Wenju Du (corresponding author), Humaira Tasnim Trina, Muhammad Touseef Ul Hassan, and Niyaz Mahmud Noman.

**Affiliation:** School of Information and Artificial Intelligence (School of Industrial Software), Yangzhou University, Yangzhou, Jiangsu, China.

**Corresponding author:** [wenjudu@yzu.edu.cn](mailto:wenjudu@yzu.edu.cn)

## Overview

This repository accompanies the manuscript investigating Delta-Aware Adaptive Early Stopping (AES) for YOLOv8m-based helmet-status detection. AES combines minimum-delta filtering, progress-dependent patience, and an initial stopping-protection period without changing the detector architecture, loss function, optimizer, or nominal training budget.

The primary evidence consists of **12 training runs on Screened Dataset 1**, with four stopping policies evaluated across three matched random seeds. AES reduced mean executed epochs by **5.90%** and mean wall-clock training time by **4.34%** relative to native standard early stopping (SES), while retaining the same recorded test metrics and stored model states within each seed. A reduced fixed-patience control (Fixed-22-Δ) achieved slightly lower mean training cost than AES. The study therefore characterizes a training-efficiency trade-off rather than claiming universal superiority.

The final manuscript uses three main figures and two supplementary figures. Preliminary pre-screening experiments are distinct from the primary results and are retained separately for transparency. The manuscript is prepared for submission to *Machine Vision and Applications*; publication or acceptance is not claimed.

## Contents

- [Experimental design](#experimental-design)
- [Dataset and integrity screening](#dataset-and-integrity-screening)
- [Primary experimental results](#primary-experimental-results)
- [Repository organization](#repository-organization)
- [Software environment](#software-environment)
- [Reproduce numerical results without retraining](#reproduce-numerical-results-without-retraining)
- [Manuscript and supplementary figures](#manuscript-and-supplementary-figures)
- [Retrain and independently evaluate](#retrain-and-independently-evaluate-requires-data-and-gpu)
- [Additional ablation and sensitivity analyses](#additional-ablation-and-sensitivity-analyses)
- [Limitations and release status](#limitations-and-release-status)
- [Citation and acknowledgments](#citation-and-acknowledgments)

## Experimental design

The study compares four stopping policies using YOLOv8m, three paired random seeds (42, 123, 2026), and a maximum of 300 epochs (12 runs in total). The same pretrained initialization and common training settings are used across the policies. The stopping fitness is validation mAP@0.5:0.95. Custom policies track meaningful improvements using the strict condition `fitness > best + min_delta`, with monitoring from epoch 1 and stopping eligible from epoch 50.

| Policy | Patience | Minimum delta | Earliest stopping eligibility |
|---|---|---|---|
| SES | Native fixed 30 | Native Ultralytics rule | Native rule |
| FES-Δ | Custom fixed 30 | 0.0005 | Epoch 50 |
| AES | Custom decreasing 30 to 12 | 0.0005 | Epoch 50 |
| Fixed-22-Δ | Custom fixed 22 | 0.0005 | Epoch 50 |

AES uses patience 30 through epoch 50, followed by `max(12, round(30 - 18 * (epoch - 50) / 250))` through epoch 300. Custom stopping does not replace standard best-checkpoint selection. See [`scripts/train_original.py`](scripts/train_original.py) for the preserved implementation and [`scripts/train.py`](scripts/train.py) for the repository-adapted copy.


### AES stopping rule

Let `e` denote the one-based epoch and `F_e` denote validation mAP@0.5:0.95. For custom policies, initialize `F_best = -infinity` and `E_best = 0` before training. Update both records only if `F_e > F_best + 0.0005`. Otherwise, retain both records.

The patience schedule (Eq. (3) in the final manuscript) is:

```text
P(e) = 30                                      if e <= 50
P(e) = max(12, round(30 - 0.072 * (e - 50)))    if e > 50
```

For AES, stop when `e >= 50` and `e - E_best >= P(e)`, or when the maximum epoch budget of 300 is reached. FES-Δ and Fixed-22-Δ use the same threshold and protection but constant patience values of 30 and 22, respectively. Native SES uses the Ultralytics stopping implementation. Native stopping is disabled (`patience=0`) for the custom policies, whose epoch-end validation callback controls termination. The normal raw-fitness `best.pt` selection is retained.

On a common fitness trajectory, AES cannot terminate later than FES-Δ because its patience never exceeds 30 and both use identical meaningful-improvement and protection rules. This conditional property does not establish convergence optimality or guaranteed test-metric retention.

### Common training configuration

| Parameter | Value |
|---|---|
| Detector / initialization | YOLOv8m / `yolov8m.pt` |
| Maximum epochs | 300 |
| Image size / batch size | 640 × 640 / 16 |
| Optimizer | AdamW |
| Initial learning rate / final LR factor | 0.001 / 0.01 |
| Momentum / weight decay | 0.937 / 0.0005 |
| Optimizer warm-up | 3 epochs |
| Mosaic / close mosaic | 1.0 / final 10 nominal epochs |
| MixUp / Copy-Paste | 0.0 / 0.0 |
| Cosine LR schedule | Disabled |
| Data-loading workers | 0 |
| AMP / deterministic training | Enabled / Enabled |
| Random seeds | 42, 123, 2026 |

## Dataset and integrity screening

The source is [Roboflow Universe, helmet_detection, version 1](https://universe.roboflow.com/mh24167-stu-yzu-edu-cn/helmet_detection-mq83z-h2kmq/dataset/1), published by `mh24167-stu-yzu-edu-cn`. The supplied source-page screenshot identifies the dataset licence as [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The processed images and labels are not redistributed here. Credit the original source and disclose preprocessing changes when reusing the data.

The original grouped dataset comprised 17,816 images and 30,000 object annotations. SHA-256 hashing of decoded pixels identified no exact cross-partition duplicates. Enhanced flip-aware cross-partition 64-bit perceptual-hash screening (Hamming distance ≤ 6) flagged 701 candidate pairs in Dataset 1: 354 train–validation, 295 train–test and 52 validation–test. The conservative exclusion policy retains the earlier split in the order train, validation, test and excludes later-split endpoints of flagged pairs. It removed 176 validation images and 150 test images (366 annotations in total), leaving training unchanged. The study reports manual inspection of 24 selected pairs; one original selection manifest is included at `data/audit/review_manifest_original.csv` (12 train–validation pairs, all at pHash distance zero; manual decisions and notes are blank). The 12 train–test selections and completed decisions for all 24 pairs remain unverified. The 701 candidates are not all manually confirmed duplicates.

| Split | Images | Helmet | No Helmet | Total annotations |
|---|---:|---:|---:|---:|
| Train | 14,140 | 11,912 | 11,913 | 23,825 |
| Validation | 1,823 | 1,604 | 1,560 | 3,164 |
| Test | 1,527 | 1,348 | 1,297 | 2,645 |
| Total | 17,490 | 14,864 | 14,770 | 29,634 |

The six original screening and audit scripts are preserved in [`dataset_preparation/`](dataset_preparation/). The evidence in [`data/audit/`](data/audit/) includes the filtered pre-screen candidate CSV, exclusion manifest, original exact-overlap report and final candidate/error reports. The final candidate CSV contains only its header, and the final error report is empty. The final audit script targets both screened datasets; the original exact-overlap script targets the original cleaned datasets. These reports are consistent with no remaining detected candidates under the applied criteria, not proof of complete source independence. The reports alone do not independently establish the number of images successfully scanned.

The original and screened dataset totals are 17,816 and 17,490 images, and 30,000 and 29,634 annotations, respectively. Screening removed 136 Helmet and 230 No Helmet instances. Only validation and test partitions were reduced; the training partition was unchanged.

See [dataset preparation and reconstruction instructions](data/dataset_instructions.md). Use the exact screened partitions rather than generating a new random split.

## Primary experimental results

Mean ± sample standard deviation across the three seeds:

| Method | Executed epochs | Training time (h) | Test mAP@0.5 | Test mAP@0.5:0.95 |
|---|---:|---:|---:|---:|
| SES | 152.67 ± 28.18 | 20.97 ± 3.90 | 0.8600 ± 0.0015 | 0.5380 ± 0.0039 |
| FES-Δ | 150.00 ± 31.95 | 20.77 ± 4.81 | 0.8600 ± 0.0015 | 0.5380 ± 0.0039 |
| AES | 143.67 ± 29.87 | 20.06 ± 4.36 | 0.8600 ± 0.0015 | 0.5380 ± 0.0039 |
| Fixed-22-Δ | 142.00 ± 31.95 | 19.78 ± 4.64 | 0.8600 ± 0.0015 | 0.5380 ± 0.0039 |

AES reduces mean executed epochs and training time by 5.90% and 4.34% relative to SES, and by 4.22% and 3.44% relative to FES-Δ. Fixed-22-Δ has the lowest mean training cost in this experiment (6.99% fewer epochs and 5.66% less time than SES). AES saves approximately nine epochs and 55 minutes per run relative to SES. The recorded test metrics match across policies within each seed. These observations do not establish universal statistical equivalence or superiority.

The saved local checkpoint verification report records 12 successfully loaded checkpoints and nine matching stored model-state and model-class comparisons (SES against each custom policy within each seed). The checkpoint files were not byte-identical. This is evidence about stored tensors and model classes, not proof of architecture or independent inference equivalence. Original checkpoint weights are not included.

- [Run-level results](results/master_results.csv)
- [Method summaries](results/method_summary.csv)
- [Paired AES comparisons](results/paired_AES_comparison.csv)
- [Consolidation report](results/verification_report.txt)
- [Checkpoint verification report](results/checkpoints/checkpoint_verification_report.txt)

### Common held-out detection metrics

All four policies have the following recorded mean ± sample SD across three seeds:

| Metric | Mean ± SD |
|---|---:|
| Precision | 0.8279 ± 0.0072 |
| Recall | 0.8433 ± 0.0049 |
| mAP@0.5 | 0.8600 ± 0.0015 |
| mAP@0.5:0.95 | 0.5380 ± 0.0039 |
| Helmet AP@0.5 | 0.9220 ± 0.0047 |
| No Helmet AP@0.5 | 0.7980 ± 0.0025 |

Training time was measured around the training function using `time.perf_counter()`, including optimization, validation, callbacks and checkpoint saving, but excluding model loading, held-out evaluation and checkpoint comparisons. Held-out evaluation used 1,527 test images (2,645 instances), image size 640, batch size 16, GPU device 0, zero workers, confidence threshold 0.001, NMS IoU 0.70, maximum detections 300, and no test-time augmentation or class-agnostic NMS.

### Delta sensitivity

Offline replay of saved SES validation fitness trajectories using the AES patience schedule:

| Minimum delta | Seed 42 | Seed 123 | Seed 2026 | Mean stopping epoch |
|---|---:|---:|---:|---:|
| 0.0000 | 116 | 155 | 167 | 146.00 |
| 0.0001 | 116 | 155 | 167 | 146.00 |
| 0.0003 | 116 | 154 | 167 | 145.67 |
| 0.0005 | 110 | 154 | 167 | 143.67 |
| 0.0010 | 108 | 142 | 155 | 135.00 |

The experimentally evaluated threshold is 0.0005. Other values are replay estimates, not separate training experiments or evidence of improved test accuracy. See [sensitivity results](results/delta_sensitivity_final.csv).

## Repository organization

| Directory | Contents |
|---|---|
| `dataset_preparation/` | Six preserved original preparation, screening and audit scripts |
| `data/` | Dataset instructions, counts, example YAML and audit evidence |
| `configs/` | Twelve saved run configurations and descriptive stopping-policy summaries |
| `scripts/` | Training, evaluation, consolidation, checkpoint verification and analysis |
| `evidence/` | Original screened evidence ZIP and extracted logs for all 12 runs |
| `results/` | Primary summaries, sensitivity results and checkpoint verification records |
| `figures/` | Three main manuscript figures and two supplementary figures |
| `tables/` | Seven supporting LaTeX tables |
| `archive/pre_screening/` | Historical preliminary experiments, configurations, scripts and figures |
| `docs/` | Package verification notes and release checklist |

The original experiments in `archive/pre_screening/` are not the primary manuscript results. Some historical figure files may be available only in earlier repository revisions or local research archives. The `tables/` directory contains supporting exports, not necessarily the exact final manuscript tables.

## Software environment

Recorded training environment: Windows 11 Pro, Python 3.11.1, PyTorch 2.11.0+cu128, CUDA 12.8, Ultralytics 8.3.232, Intel Core i7-14650HX, 16 GB RAM and NVIDIA GeForce RTX 5060 Laptop GPU (8 GB).

- `requirements.txt`: pinned dependency list.
- `requirements-analysis.txt`: smaller analysis-only dependency list.
- `requirements-original.txt`: preserved original dependency record.
- `requirements-lock.txt`: exported local environment, including CUDA-specific PyTorch versions. This is an environment record, not a tested portable installation recipe.

Install the compatible CUDA-enabled PyTorch build for your system before installing training dependencies. Review the lock file and resolve platform-specific packages as needed. Exact installation on a new machine has not been verified.

## Reproduce numerical results without retraining

Clone the repository (or download its source archive) and open a terminal in its root directory. Example using PowerShell and an analysis-only virtual environment:

```powershell
git clone https://github.com/rashiduzzaman40/YOLOv8m-Delta-Aware-AES.git
cd YOLOv8m-Delta-Aware-AES
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Use Python with the analysis dependencies installed:

```powershell
python -m pip install -r requirements-analysis.txt
python scripts/consolidate_screened_experiments.py --root evidence/runs --out regenerated_results
python scripts/generate_publication.py --out regenerated_publication
```

The consolidation uses saved logs and metadata, not original model weights. The original report records 12/12 runs and a near-boundary native SES decision warning for seed 2026. A standalone replay at saved precision may not reproduce every native stopping decision. The publication generator produces supporting tables and earlier figure layouts, not a verbatim final manuscript export.

### Regenerate final data-derived figures

The figure scripts use the original saved evidence ZIP and write outputs to `regenerated_figures/`, rather than overwriting the supplied publication figures.

```powershell
python scripts/generate_figures.py
```

Script names retain the numbering of the earlier manuscript for compatibility: `generate_figure3_final.py` corresponds to current Figure 2, `generate_figure4_final.py` to Figure 3, and `generate_figure5_final.py` to Figure S2. The last script reconstructs the stopping-epoch comparison from recorded results; its layout may differ slightly from the supplied PDF.

## Manuscript and supplementary figures

The final manuscript contains three figures, and the supplementary material contains two figures. Figure 1 is supplied artwork showing the screened-dataset workflow and adaptive patience schedule (Eq. (3) in the condensed manuscript). Figure S1 is the original training-label plot. Figures 2, 3 and S2 are data-derived. The generator for Figure S2 is a reconstruction from recorded results and may differ slightly in layout from the final PDF.

| Figure | Supplied file |
|---|---|
| 1 | [AES workflow](figures/aes_workflow_final.pdf) |
| 2 | [Validation fitness trajectories and stopping epochs](figures/aes_validation_metrics_final.pdf) |
| 3 | [Minimum-delta sensitivity](figures/delta_sensitivity_final.pdf) |
| S1 | [Training labels](figures/labels.jpg) |
| S2 | [Seed-wise stopping epoch comparison](figures/stopping_epoch_comparison_final.pdf) |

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

## Additional ablation and sensitivity analyses

Two supplementary offline replay analyses were conducted using the recorded SES validation fitness trajectories from Screened Dataset 1.

### Extended Fixed-Patience Sensitivity Analysis

Six fixed-patience settings (10, 15, 20, 22, 25, and 30 epochs) and the proposed AES strategy were evaluated across random seeds 42, 123, and 2026, resulting in 21 configuration–seed replay evaluations.

Neither fixed-patience setting of 10 or 15 epochs retained the highest recorded validation fitness in any of the three seeds. Fixed-22-Δ and AES retained the recorded validation fitness peak across all three seeds.

| Configuration | Mean epochs ± SD | Reduction vs SES (%) | Mean fitness loss | Peak retention |
|---|---:|---:|---:|---:|
| SES (measured reference) | 152.67 ± 28.18 | 0.00 | 0.00000 | 3/3 |
| Fixed-10-Δ | 54.33 ± 4.51 | 64.41 | 0.00788 | 0/3 |
| Fixed-15-Δ | 64.00 ± 14.00 | 58.08 | 0.00665 | 0/3 |
| Fixed-20-Δ | 133.00 ± 43.86 | 12.88 | 0.00025 | 2/3 |
| Fixed-22-Δ | 142.00 ± 31.95 | 6.99 | 0.00000 | 3/3 |
| Fixed-25-Δ | 145.00 ± 31.95 | 5.02 | 0.00000 | 3/3 |
| Fixed-30-Δ | 150.00 ± 31.95 | 1.75 | 0.00000 | 3/3 |
| AES | 143.67 ± 29.87 | 5.90 | 0.00000 | 3/3 |

Peak retention refers only to the highest recorded SES validation fitness, not the unknown maximum under a full 300-epoch run. Fitness loss is expressed on the 0–1 scale.

### Component-Level Factorial Ablation

A complete 2 × 2 × 2 factorial design was evaluated to examine the individual effects of minimum-delta filtering, stopping protection, and progress-dependent patience.

The analysis comprised eight configurations and three random seeds, resulting in 24 offline replay evaluations.

The factors are minimum delta (0 or 0.0005), stopping protection (disabled or epoch 50), and patience (fixed 30 or adaptive 30→12). The adaptive schedule remains anchored at epoch 50 even when protection is disabled. All eight configurations retain the recorded validation peak in all three seeds.

| Component | Average marginal epoch reduction | Share (%) |
|---|---:|---:|
| Progress-dependent patience | 6.50 | 72.22 |
| Minimum-delta filtering | 2.50 | 27.78 |
| Stopping protection | 0.00 | 0.00 |
| Total | 9.00 | 100.00 |

These are descriptive marginal effects conditional on the replay design, not statistical significance or universal contributions. The protection gate did not affect termination under the recorded trajectories.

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

## Limitations and release status

This study evaluates two-class head/helmet detection, not complete rider association or traffic-law violation identification. Results are restricted to the evaluated dataset, hardware, configurations and three seeds. Screening reduces identified cross-partition similarity risks under the stated criteria; it does not guarantee complete independence.

The repository includes logs, original screening scripts, audit records, an exclusion manifest, environment records and final figures. It does not include the actual dataset images, full retained-image manifest, original trained weights or verified manual review decisions. The original dataset preparation scripts retain Windows paths and require the corresponding input datasets; the final audit also expects Screened Dataset 2. Further portability and independent data reconstruction testing remain necessary.

The supplied `LICENSE` contains AGPL-3.0 text; copyright-holder and coauthor release approval and licensing compatibility remain unverified. The source dataset licence is separate from the software licence. Review historical paths and metadata before public release, confirm third-party software obligations, and verify public repository access before claiming it in the manuscript. See [release checklist](docs/RELEASE_CHECKLIST.md).

## Citation and acknowledgments

If you use this work, please cite the manuscript (bibliographic details will be updated if published):

```bibtex
@unpublished{rashiduzzaman_delta_aware_aes,
  author = {Rashiduzzaman, Md and Du, Wenju and Trina, Humaira Tasnim
            and Hassan, Muhammad Touseef Ul and Noman, Niyaz Mahmud},
  title  = {Delta-Aware Adaptive Early Stopping for Efficient
            YOLOv8m-Based Motorcycle Helmet Detection},
  note   = {Manuscript in preparation for journal submission}
}
```

**Funding:** China Post-doctoral Science Foundation (2025M772885) and Yangzhou Municipal Science and Technology Program (SZR2025000010), as reported in the manuscript.

**AI use:** ChatGPT (OpenAI) assisted with drafting, language refinement, structural organization, mathematical presentation, LaTeX formatting, suggesting supplementary ablation analyses, developing Python analysis scripts, and interpreting recorded results. The authors are responsible for reviewing and verifying AI-assisted content and analysis outputs and for the scientific integrity of the work.

**Data source:** Roboflow Universe, `mh24167-stu-yzu-edu-cn/helmet_detection`, version 1. The data-source license is separate from the repository software license; see the dataset and release-status sections above.
