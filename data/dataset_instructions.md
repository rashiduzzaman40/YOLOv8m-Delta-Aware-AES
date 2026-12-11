# Screened Dataset 1: preparation and audit records

Source: [Roboflow Universe, helmet_detection, version 1](https://universe.roboflow.com/mh24167-stu-yzu-edu-cn/helmet_detection-mq83z-h2kmq/dataset/1), creator `mh24167-stu-yzu-edu-cn`. The supplied source-page screenshot identifies [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Attribute the source and disclose changes. The processed dataset is not included.

## Required data

Use the authors' exact original grouped dataset and screened partitions, not a new random split. The original grouped data contain 17,816 images and 30,000 annotations. Screening removes 176 validation and 150 test images (366 annotations); all training images are preserved. See [final counts](dataset_counts.csv). The expected screened layout is `Dataset_1_screened/images/{train,val,test}` and `Dataset_1_screened/labels/{train,val,test}` with `data_screened.yaml`. YOLO labels use class 0 Helmet and class 1 No Helmet, with normalized bounding boxes. The included [example YAML](data_screened.example.yaml) is not byte-identical to the original.

## Evidence supplied

| File under `audit/` | Meaning |
|---|---|
| `dataset1_prescreen_candidates.csv` | Filtered 701 Dataset 1 cross-split pHash candidates (distance ≤ 6) |
| `screening_exclusions.csv` | Original exclusion manifest: 326 images |
| `dataset_overlap_report.txt` | Original cleaned-dataset exact overlap audit, not the final screened audit |
| `final_near_duplicate_candidates.csv` | Final combined screened-dataset candidate report; header only |
| `final_near_duplicate_scan_errors.txt` | Final combined audit error report; empty |

The study reports manual review of 24 selected pairs. One original selection manifest is included as `audit/review_manifest_original.csv` (12 train–validation pairs at pHash distance zero, blank manual decisions and notes). The other 12 selections and completed decisions remain unverified. Candidate pairs are not necessarily confirmed duplicates. The empty final reports do not by themselves prove all expected images were scanned or complete source independence.

## Original scripts and reconstruction

The six scripts under `../dataset_preparation/` retain their historical Windows paths. Review the paths and expected input structures before executing. In particular, `prepare_dataset_1_screened.py` expects the original grouped dataset and `near_duplicate_candidates.csv` in the research root, defaults to a dry run, and refuses to overwrite an existing screened dataset. Its output YAML is named `data_clean.yaml`; the training records reference `data_screened.yaml`. Preserve and verify the actual original YAML used for training. The filtered candidate record supports the Dataset 1 exclusion policy, but should not be presented as the complete original multi-dataset report.

The final audit script expects both `Dataset_1_screened` and `Dataset_2_screened`. The original exact-overlap script expects the original cleaned datasets. Do not run them as though they operate on the same dataset versions. The actual original images, complete retained-file manifest and full source-to-processed reconstruction evidence are still needed for independent reconstruction. Preserve original records, and redact sensitive paths only in a separate public copy with changes documented.
