"""Read-only near-duplicate candidate audit for the two helmet datasets.
Dependencies: pillow, numpy, scipy. No files are deleted or changed.
"""
from pathlib import Path
from collections import defaultdict, Counter
import csv
import hashlib
import numpy as np
from PIL import Image, ImageOps
from scipy.fft import dctn

ROOT = Path(r"D:\Research_Program")
DATASETS = {
    "Dataset_1_Screened": {
        s: ROOT / "Dataset_1_screened" / "images" / s
        for s in ("train", "val", "test")
    },
    "Dataset_2_Screened": {
        s: ROOT / "Dataset_2_screened" / folder / "images"
        for s, folder in (("train", "train"), ("val", "valid"), ("test", "test"))
    },
}
EXPECTED = {
    "Dataset_1_Screened": {"train": 14140, "val": 1823, "test": 1527},
    "Dataset_2_Screened": {"train": 1960, "val": 680, "test": 390},
}
EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
THRESHOLD = 6  # Hamming distance, out of 64 bits; screening heuristic only
REPORT = ROOT / "final_near_duplicate_candidates.csv"
ERROR_REPORT = ROOT / "final_near_duplicate_scan_errors.txt"


def phash(gray):
    pixels = np.asarray(gray.resize((32, 32), Image.Resampling.LANCZOS), dtype=float)
    low = dctn(pixels, type=2, norm="ortho")[:8, :8]
    bits = (low > np.median(low)).ravel()
    return int.from_bytes(np.packbits(bits).tobytes(), "big")


def source_name(path):
    # Roboflow exports commonly append .rf.<hash> to the original name.
    # Matching stems are clues, not proof of shared source images.
    return path.stem.lower().split(".rf.", 1)[0]


def bands(h):
    # Split 64 bits into THRESHOLD+1 non-overlapping bands. A pair
    # within THRESHOLD bit differences must share at least one band.
    n = THRESHOLD + 1
    for i in range(n):
        start, end = (64*i)//n, (64*(i+1))//n
        yield i, (h >> start) & ((1 << (end-start))-1)


def audit():
    records = []
    hash_index = defaultdict(list)
    name_index = defaultdict(list)
    exact_index = defaultdict(list)
    errors = []
    counts = Counter()
    pair_counts = Counter()
    affected = defaultdict(set)
    for dataset, splits in DATASETS.items():
        for split, folder in splits.items():
            if not folder.is_dir():
                raise FileNotFoundError(folder)
    if not 0 <= THRESHOLD < 64:
        raise ValueError("THRESHOLD must be between 0 and 63")
    print("=" * 65)
    print("NEAR-DUPLICATE CANDIDATE AUDIT (READ ONLY)")
    print("pHash distance threshold:", THRESHOLD)
    print("=" * 65)
    fields = ["relationship", "reason", "phash_distance", "dataset_a", "split_a", "path_a", "dataset_b", "split_b", "path_b"]
    with REPORT.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        for dataset, splits in DATASETS.items():
            for split, folder in splits.items():
                images = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in EXT)
                if len(images) != EXPECTED[dataset][split]:
                    raise ValueError(f"{dataset}/{split}: expected {EXPECTED[dataset][split]} images, found {len(images)}")
                print(f"\nScanning {dataset} / {split}: {len(images)} images", flush=True)
                for j, path in enumerate(images, 1):
                    try:
                        with Image.open(path) as im:
                            rgb = ImageOps.exif_transpose(im).convert("RGB")
                            exact = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
                            gray = rgb.convert("L")
                            normal = phash(gray)
                            flipped = phash(ImageOps.mirror(gray))
                    except Exception as exc:
                        errors.append((path, str(exc)))
                        continue
                    name = source_name(path)
                    candidates = set(name_index[name]) | set(exact_index[exact])
                    for h in (normal, flipped):
                        for band in bands(h):
                            candidates.update(hash_index[band])
                    for k in sorted(candidates):
                        other_dataset, other_split, other_path, other_hash, other_name, other_exact = records[k]
                        same_exact = exact == other_exact
                        if dataset != other_dataset:
                            relationship = "cross_dataset"
                        elif split != other_split:
                            relationship = "cross_split_" + dataset
                        elif same_exact:
                            relationship = "same_split_exact_" + dataset
                        else:
                            continue
                        distance = min((normal ^ other_hash).bit_count(), (flipped ^ other_hash).bit_count())
                        reasons = []
                        if same_exact:
                            reasons.append("identical_pixels")
                        if distance <= THRESHOLD:
                            reasons.append("perceptual_hash")
                        if name == other_name:
                            reasons.append("matching_source_name")
                        if not reasons:
                            continue
                        writer.writerow([relationship, ";".join(reasons), distance, other_dataset, other_split, str(other_path), dataset, split, str(path)])
                        pair_counts[relationship] += 1
                        affected[(relationship, dataset, split)].add(path)
                        affected[(relationship, other_dataset, other_split)].add(other_path)
                    idx = len(records)
                    records.append((dataset, split, path, normal, name, exact))
                    name_index[name].append(idx)
                    exact_index[exact].append(idx)
                    for band in bands(normal):
                        hash_index[band].append(idx)
                    counts[(dataset, split)] += 1
                    if j % 500 == 0:
                        print(f"  {j}/{len(images)} processed", flush=True)
    with ERROR_REPORT.open("w", encoding="utf-8") as f:
        for path, error in errors:
            f.write(f"{path} | {error}\n")
    print("\n" + "=" * 65)
    print("FINAL NEAR-DUPLICATE SCREENING RESULTS")
    print("Successfully scanned images:", len(records))
    print("Unreadable images:", len(errors))
    for relationship in ["cross_dataset"] + ["cross_split_" + d for d in DATASETS] + ["same_split_exact_" + d for d in DATASETS]:
        print(f"{relationship} candidate pairs: {pair_counts[relationship]}")
        for (rel, dataset, split), paths in sorted(affected.items()):
            if rel == relationship:
                print(f"  {dataset} / {split}: {len(paths)} distinct images flagged")
    cross_exact = 0
    split_exact = Counter()
    for indices in exact_index.values():
        if len(indices) < 2:
            continue
        groups = defaultdict(set)
        for i in indices:
            dataset, split, *_ = records[i]
            groups[dataset].add(split)
        if len(groups) > 1:
            cross_exact += 1
        for dataset, splits in groups.items():
            if len(splits) > 1:
                split_exact[dataset] += 1
    print("\nFINAL EXACT-PIXEL AUDIT")
    print("Unique decoded images:", len(exact_index))
    print("Cross-dataset identical image groups:", cross_exact)
    for dataset in DATASETS:
        print(f"{dataset} cross-split exact duplicate groups: {split_exact[dataset]}")
    passed = (not errors and len(records) == sum(sum(v.values()) for v in EXPECTED.values())
              and not cross_exact and not any(split_exact.values())
              and not pair_counts["cross_dataset"]
              and not any(pair_counts["cross_split_" + d] or pair_counts["same_split_exact_" + d] for d in DATASETS))
    print("\nFINAL AUDIT:", "PASS under configured screening criteria" if passed else "REVIEW REQUIRED")
    print("Candidate report:", REPORT)
    print("Error report:", ERROR_REPORT)
    print("Candidates require manual verification. No images removed.")


if __name__ == "__main__":
    audit()
