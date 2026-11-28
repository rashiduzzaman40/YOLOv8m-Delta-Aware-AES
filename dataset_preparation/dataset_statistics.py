
from pathlib import Path
import yaml
from collections import Counter

yaml_path = Path(
    r"D:\Research_Program\Dataset_1\data.yaml"
)

with yaml_path.open("r", encoding="utf-8") as f:
    data = yaml.safe_load(f)

root = Path(data.get("path") or yaml_path.parent)

if not root.is_absolute():
    root = yaml_path.parent / root

names = data["names"]

extensions = {
    ".jpg", ".jpeg", ".png",
    ".bmp", ".webp", ".tif", ".tiff"
}

total_images = 0
total_counts = Counter()

print("=" * 60)
print("DATASET ANNOTATION STATISTICS")
print("=" * 60)
print("Dataset root:", root)
print("Classes:", names)

for split in ["train", "val", "test"]:

    if split not in data:
        print(f"\n{split}: Not defined in YAML")
        continue

    relative_path = str(data[split])
    image_dir = Path(relative_path)

    # Resolve dataset paths
    if not image_dir.is_absolute():
        image_dir = root / relative_path

        # Handle Roboflow relative paths
        if not image_dir.is_dir():
            if relative_path.startswith("../"):
                image_dir = root / relative_path[3:]

    image_dir = image_dir.resolve()

    print(f"\n{split.upper()}")
    print("Image directory:", image_dir)

    if not image_dir.is_dir():
        raise FileNotFoundError(
            f"Image folder not found: {image_dir}"
        )

    images = [
        p for p in image_dir.rglob("*")
        if p.is_file()
        and p.suffix.lower() in extensions
    ]

    counts = Counter()
    missing_labels = 0
    empty_labels = 0

    for image in images:

        parts = list(image.parts)

        if "images" not in parts:
            raise ValueError(
                f"Cannot determine label path: {image}"
            )

        idx = len(parts) - 1 - parts[::-1].index("images")
        parts[idx] = "labels"

        label = Path(*parts).with_suffix(".txt")

        if not label.exists():
            missing_labels += 1
            continue

        lines = [
            line for line in label.read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip()
        ]

        if not lines:
            empty_labels += 1

        for line in lines:

            cls = int(line.split()[0])

            if cls not in range(len(names)):
                raise ValueError(
                    f"Unexpected class {cls} in {label}"
                )

            counts[cls] += 1

    print("Images:", len(images))

    for cls in range(len(names)):
        print(f"{names[cls]} instances:", counts[cls])

    print("Total instances:", sum(counts.values()))
    print("Missing label files:", missing_labels)
    print("Empty label files:", empty_labels)

    total_images += len(images)
    total_counts.update(counts)

print("\n" + "=" * 60)
print("OVERALL DATASET STATISTICS")
print("=" * 60)

print("Total images:", total_images)

for cls in range(len(names)):
    print(f"{names[cls]} instances:", total_counts[cls])

print("Total instances:", sum(total_counts.values()))
print("=" * 60)
