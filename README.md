# Delta-Aware Adaptive Early Stopping for Efficient YOLOv8m-Based Motorcycle Helmet Detection

## Overview

This repository accompanies our research manuscript on delta-aware adaptive early stopping (AES) for efficient YOLOv8m-based motorcycle helmet detection.

The proposed approach combines a minimum meaningful-improvement threshold with a progressively decreasing patience schedule to reduce unnecessary training epochs without modifying the detector architecture.

## Early-Stopping Strategies

| Method | Minimum Delta | Patience | Protection Epoch |
|---|---:|---:|---:|
| SES | — | 30 | — |
| FES-Δ | 0.0005 | 30 | 50 |
| AES (Proposed) | 0.0005 | 30 → 12 | 50 |
| Fixed-22-Δ | 0.0005 | 22 | 50 |

## Experimental Configuration

- Model: YOLOv8m
- Pretrained weights: yolov8m.pt
- Maximum epochs: 300
- Image size: 640 × 640
- Batch size: 16
- Optimizer: AdamW
- Initial learning rate: 0.001
- Random seeds: 42, 123, 2026
- Ultralytics: 8.3.232
- GPU: NVIDIA GeForce RTX 5060 Laptop GPU

## Original Experimental Dataset

| Split | Images | Helmet | No Helmet | Total annotations |
|---|---:|---:|---:|---:|
| Training | 14,140 | 11,912 | 11,913 | 23,825 |
| Validation | 1,999 | 1,681 | 1,680 | 3,361 |
| Test | 1,677 | 1,407 | 1,407 | 2,814 |
| Total | 17,816 | 15,000 | 15,000 | 30,000 |

## Preliminary Experimental Results

| Method | Stopping Epoch (Mean ± SD) | Training Time (h) | mAP@0.5:0.95 |
|---|---:|---:|---:|
| SES | 200.3 ± 45.5 | 28.34 | 0.5504 |
| FES-Δ | 168.3 ± 29.5 | 23.99 | 0.5506 |
| AES | 160.3 ± 27.5 | 22.79 | 0.5503 |
| Fixed-22-Δ | 139.3 ± 47.1 | 19.10 | 0.5487 |

Relative to SES, AES achieved approximately:

- 20.0% reduction in executed training epochs.
- 19.6% reduction in wall-clock training time.
- 4.75% additional epoch reduction compared with FES-Δ.

## Dataset Integrity Audit

A post-experimental integrity audit identified 701 potential cross-split near-duplicate pairs. Visual inspection of 24 selected pairs confirmed shared-source images across training and evaluation subsets.

Following conservative screening, 326 candidate-associated images were excluded.

| Property | Original | Screened |
|---|---:|---:|
| Training images | 14,140 | 14,140 |
| Validation images | 1,999 | 1,823 |
| Test images | 1,677 | 1,527 |
| Total images | 17,816 | 17,490 |
| Total annotations | 30,000 | 29,634 |

The screened dataset passed the configured exact and near-duplicate screening criteria.

The reported experimental results were obtained before additional screening and should be interpreted as preliminary evidence. Further training experiments are required to establish robustness and generalizability.

## Minimum-Delta Sensitivity Analysis

| Minimum Delta | Mean Stopping Epoch ± SD | Reduction vs. SES |
|---|---:|---:|
| 0.0001 | 175.0 ± 39.3 | 12.65% |
| 0.0003 | 162.3 ± 27.7 | 18.97% |
| 0.0005 | 160.3 ± 27.5 | 19.97% |
| 0.0010 | 157.3 ± 31.1 | 21.46% |

The sensitivity analysis was conducted through offline replay of recorded validation fitness trajectories rather than independent model retraining.

## Authors

- Md Rashiduzzaman
- Wenju Du (Corresponding Author)
- Humaira Tasnim Trina
- Muhammad Touseef Ul Hassan
- Niyaz Mahmud Noman

School of Information and Artificial Intelligence (School of Industrial Software), Yangzhou University, Yangzhou, Jiangsu, China.

## Dataset Source

Roboflow Universe — Helmet Detection Dataset, Version 1, CC BY 4.0.

## Acknowledgments

This work was supported by the China Postdoctoral Science Foundation (Grant No. 2025M772885) and the Yangzhou Municipal Science and Technology Program (Grant No. SZR2025000010).

## Manuscript Status

Research manuscript in preparation. Experimental code, configurations, and supporting materials are being organized for reproducibility.
