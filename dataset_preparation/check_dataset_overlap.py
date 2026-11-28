
from pathlib import Path
from collections import defaultdict
import hashlib
from PIL import Image, ImageOps

ROOT = Path(r"D:\Research_Program")

DATASETS = {
    "Dataset_1_Two_Class": {
        "train": ROOT / "Dataset_clean_grouped_v2/images/train",
        "val": ROOT / "Dataset_clean_grouped_v2/images/val",
        "test": ROOT / "Dataset_clean_grouped_v2/images/test",
    },
    "Dataset_2_Four_Class_Clean": {
        "train": ROOT / "Dataset_2_clean/train/images",
        "val": ROOT / "Dataset_2_clean/valid/images",
        "test": ROOT / "Dataset_2_clean/test/images",
    }
}

EXTENSIONS = {
    ".jpg", ".jpeg", ".png",
    ".bmp", ".webp", ".tif", ".tiff"
}

def image_hash(path):
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        h = hashlib.sha256()
        h.update(str(img.size).encode())
        h.update(img.tobytes())
        return h.hexdigest()

records = defaultdict(list)
errors = []

print("=" * 65)
print("DATASET OVERLAP AND LEAKAGE CHECK")
print("=" * 65)

for dataset, splits in DATASETS.items():

    for split, folder in splits.items():

        if not folder.is_dir():
            raise FileNotFoundError(folder)

        images = [
            p for p in folder.rglob("*")
            if p.is_file()
            and p.suffix.lower() in EXTENSIONS
        ]

        print(f"\nScanning {dataset} / {split}")
        print("Images:", len(images))

        for path in images:
            try:
                digest = image_hash(path)
                records[digest].append(
                    (dataset, split, path)
                )
            except Exception as e:
                errors.append((path, str(e)))

cross_dataset = []
within_dataset = defaultdict(list)

for digest, items in records.items():

    dataset_names = {x[0] for x in items}

    if len(dataset_names) > 1:
        cross_dataset.append(items)

    for dataset in dataset_names:

        subset = [
            x for x in items if x[0] == dataset
        ]

        split_names = {x[1] for x in subset}

        if len(split_names) > 1:
            within_dataset[dataset].append(subset)

print("\n" + "=" * 65)
print("FINAL OVERLAP RESULTS")
print("=" * 65)

print("Successfully scanned images:",
      sum(len(x) for x in records.values()))

print("Unique decoded images:", len(records))
print("Unreadable images:", len(errors))

print("\nCross-dataset identical image groups:",
      len(cross_dataset))

for dataset in DATASETS:
    print(
        f"{dataset} cross-split duplicate groups:",
        len(within_dataset[dataset])
    )

report_path = ROOT / "dataset_overlap_report.txt"

with report_path.open("w", encoding="utf-8") as f:

    f.write("CROSS-DATASET DUPLICATES\n")

    for group in cross_dataset:
        for dataset, split, path in group:
            f.write(f"{dataset} | {split} | {path}\n")
        f.write("\n")

    f.write("\nWITHIN-DATASET CROSS-SPLIT DUPLICATES\n")

    for dataset, groups in within_dataset.items():
        for group in groups:
            for name, split, path in group:
                f.write(f"{name} | {split} | {path}\n")
            f.write("\n")

    f.write("\nUNREADABLE IMAGES\n")

    for path, error in errors:
        f.write(f"{path} | {error}\n")

print("\nReport saved to:", report_path)
print("=" * 65)
