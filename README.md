# Delta-Aware Adaptive Early Stopping for Efficient YOLOv8m-Based Motorcycle Helmet Detection

Research code and experimental evidence for the screened-dataset study. The primary results are from **Screened Dataset 1**; preliminary experiments are retained separately for transparency. This package is prepared for author review before public release.

## Experimental design

The study compares four stopping policies using YOLOv8m, three paired random seeds (42, 123, 2026), and a maximum of 300 epochs (12 runs in total). The same pretrained initialization and common training settings are used across the policies. The stopping fitness is validation mAP@0.5:0.95. Custom policies track meaningful improvements using the strict condition `fitness > best + min_delta`, with monitoring from epoch 1 and stopping eligible from epoch 50.

| Policy | Patience | Minimum delta | Earliest stopping eligibility |
|---|---|---|---|
| SES | Native fixed 30 | Native Ultralytics rule | Native rule |
| FES-Δ | Custom fixed 30 | 0.0005 | Epoch 50 |
| AES | Custom decreasing 30 to 12 | 0.0005 | Epoch 50 |
| Fixed-22-Δ | Custom fixed 22 | 0.0005 | Epoch 50 |

AES uses patience 30 through epoch 50, followed by `max(12, round(30 - 18 * (epoch - 50) / 250))` through epoch 300. Custom stopping does not replace standard best-checkpoint selection. See [`scripts/train_original.py`](scripts/train_original.py) for the preserved implementation and [`scripts/train.py`](scripts/train.py) for the repository-adapted copy.

## Dataset and integrity screening

The source is [Roboflow Universe, helmet_detection, version 1](https://universe.roboflow.com/mh24167-stu-yzu-edu-cn/helmet_detection-mq83z-h2kmq/dataset/1), published by `mh24167-stu-yzu-edu-cn`. The supplied source-page screenshot identifies the dataset licence as [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The processed images and labels are not redistributed here. Credit the original source and disclose preprocessing changes when reusing the data.

The original grouped dataset comprised 17,816 images and 30,000 object annotations. Enhanced cross-partition perceptual-hash screening (Hamming distance ≤ 6) flagged 701 candidate pairs in Dataset 1: 354 train–validation, 295 train–test and 52 validation–test. The conservative exclusion policy retains the earlier split in the order train, validation, test and excludes later-split endpoints of flagged pairs. It removed 176 validation images and 150 test images (366 annotations in total), leaving training unchanged. The study reports manual inspection of 24 selected pairs; one original selection manifest is included at `data/audit/review_manifest_original.csv` (12 train–validation pairs, all at pHash distance zero; manual decisions and notes are blank). The 12 train–test selections and completed decisions for all 24 pairs remain unverified. The 701 candidates are not all manually confirmed duplicates.

| Split | Images | Helmet | No Helmet | Total annotations |
|---|---:|---:|---:|---:|
| Train | 14,140 | 11,912 | 11,913 | 23,825 |
| Validation | 1,823 | 1,604 | 1,560 | 3,164 |
| Test | 1,527 | 1,348 | 1,297 | 2,645 |
| Total | 17,490 | 14,864 | 14,770 | 29,634 |

The six original screening and audit scripts are preserved in [`dataset_preparation/`](dataset_preparation/). The evidence in [`data/audit/`](data/audit/) includes the filtered pre-screen candidate CSV, exclusion manifest, original exact-overlap report and final candidate/error reports. The final candidate CSV contains only its header, and the final error report is empty. The final audit script targets both screened datasets; the original exact-overlap script targets the original cleaned datasets. These reports are consistent with no remaining detected candidates under the applied criteria, not proof of complete source independence. The reports alone do not independently establish the number of images successfully scanned.

See [dataset preparation and reconstruction instructions](data/dataset_instructions.md). Use the exact screened partitions rather than generating a new random split.

## Primary experimental results

Mean ± sample standard deviation across the three seeds:

| Method | Executed epochs | Training time (h) | Test mAP@0.5 | Test mAP@0.5:0.95 |
|---|---:|---:|---:|---:|
| SES | 152.67 ± 28.18 | 20.97 ± 3.90 | 0.8600 ± 0.0015 | 0.5380 ± 0.0039 |
| FES-Δ | 150.00 ± 31.95 | 20.77 ± 4.81 | 0.8600 ± 0.0015 | 0.5380 ± 0.0039 |
| AES | 143.67 ± 29.87 | 20.06 ± 4.36 | 0.8600 ± 0.0015 | 0.5380 ± 0.0039 |
| Fixed-22-Δ | 142.00 ± 31.95 | 19.78 ± 4.64 | 0.8600 ± 0.0015 | 0.5380 ± 0.0039 |

AES reduces mean executed epochs and training time by 5.90% and 4.34% relative to SES, and by 4.22% and 3.44% relative to FES-Δ. Fixed-22-Δ has the lowest mean training cost in this experiment. The recorded test metrics match across policies within each seed. These observations do not establish universal statistical equivalence or superiority.

The saved local checkpoint verification report records 12 successfully loaded checkpoints and nine matching stored model-state and model-class comparisons (SES against each custom policy within each seed). The checkpoint files were not byte-identical. This is evidence about stored tensors and model classes, not proof of architecture or independent inference equivalence. Original checkpoint weights are not included.

- [Run-level results](results/master_results.csv)
- [Method summaries](results/method_summary.csv)
- [Paired AES comparisons](results/paired_AES_comparison.csv)
- [Consolidation report](results/verification_report.txt)
- [Checkpoint verification report](results/checkpoints/checkpoint_verification_report.txt)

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
| `figures/` | Final five manuscript figures |
| `tables/` | Seven supporting LaTeX tables |
| `archive/pre_screening/` | Historical preliminary experiments, configurations, scripts and figures |
| `docs/` | Package verification notes and release checklist |

The original experiments in `archive/pre_screening/` are not the primary manuscript results.

## Software environment

Recorded training environment: Windows, Python 3.11.1, PyTorch 2.11.0+cu128, CUDA 12.8, Ultralytics 8.3.232 and NVIDIA RTX 5060 Laptop GPU.

- `requirements.txt`: pinned dependency list.
- `requirements-analysis.txt`: smaller analysis-only dependency list.
- `requirements-original.txt`: preserved original dependency record.
- `requirements-lock.txt`: exported local environment, including CUDA-specific PyTorch versions. This is an environment record, not a tested portable installation recipe.

Install the compatible CUDA-enabled PyTorch build for your system before installing training dependencies. Review the lock file and resolve platform-specific packages as needed. Exact installation on a new machine has not been verified.

## Reproduce numerical results without retraining

From the repository root, use Python with the analysis dependencies installed:

```powershell
python -m pip install -r requirements-analysis.txt
python scripts/consolidate_screened_experiments.py --root evidence/runs --out regenerated_results
python scripts/generate_publication.py --out regenerated_publication
```

The consolidation uses saved logs and metadata, not original model weights. The original report records 12/12 runs and a near-boundary native SES decision warning for seed 2026. A standalone replay at saved precision may not reproduce every native stopping decision. The publication generator produces supporting tables and earlier figure layouts, not a verbatim final manuscript export.

### Regenerate final data-derived figures

The corrected Figure 3–5 scripts write to `regenerated_figures/`, including the Figure 4 sensitivity CSV, to protect the supplied publication files.

```powershell
python scripts/generate_figures.py
```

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
