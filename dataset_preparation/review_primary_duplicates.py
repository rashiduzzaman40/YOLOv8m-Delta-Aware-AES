"""Read-only contact sheets for manually reviewing near-duplicate candidates."""
import argparse
import csv
import textwrap
from pathlib import Path, PureWindowsPath
from PIL import Image, ImageOps, ImageDraw, ImageFont

ORIGINAL_ROOT = PureWindowsPath(r"D:\Research_Program")
RELATIONSHIP = "cross_split_Dataset_1_Two_Class"
SPLIT_ORDER = {("train", "test"): 0, ("train", "val"): 1,
               ("val", "test"): 2}
FONT = ImageFont.load_default()
try:
    FONT = ImageFont.truetype("arial.ttf", 17)
except OSError:
    pass

def resolve_image(root, path):
    relative = PureWindowsPath(path).relative_to(ORIGINAL_ROOT)
    return root.joinpath(*relative.parts)

def fit_image(path, size):
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        return ImageOps.contain(image, size)

def draw_panel(canvas, draw, row, root, side, x, y):
    path = resolve_image(root, row[f"path_{side}"])
    draw.text((x, y), row[f"split_{side}"].upper(), fill="black", font=FONT)
    try:
        image = fit_image(path, (490, 285))
        canvas.paste(image, (x + (490-image.width)//2, y+25))
    except (OSError, ValueError) as error:
        draw.text((x, y+40), f"Image unavailable: {type(error).__name__}",
                  fill="black", font=FONT)
        print(f"IMAGE ERROR: {path}: {error}")
    name = path.name
    for i, line in enumerate(textwrap.wrap(name, width=52)[:3]):
        draw.text((x, y+312+i*19), line, fill="black", font=FONT)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(str(ORIGINAL_ROOT)))
    parser.add_argument("--limit", type=int, default=12,
                        help="Number of pairs; 0 means all remaining pairs")
    parser.add_argument("--offset", type=int, default=0)
    args = parser.parse_args()
    if args.offset < 0 or args.limit < 0:
        parser.error("Offset and limit must be nonnegative.")
    root = args.root
    with (root/"near_duplicate_candidates.csv").open(
            encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["relationship"] == RELATIONSHIP]
    rows.sort(key=lambda r: (SPLIT_ORDER.get((r["split_a"], r["split_b"]), 9),
                             int(r["phash_distance"]), r["path_b"], r["path_a"]))
    # Within each split/distance tier, prioritize one pair per evaluation image.
    ordered = []
    from itertools import groupby
    for _, group in groupby(rows, key=lambda r: (
            r["split_a"], r["split_b"], int(r["phash_distance"]))):
        seen, deferred = set(), []
        for row in group:
            key = row["path_b"]
            if key in seen:
                deferred.append(row)
            else:
                ordered.append(row)
                seen.add(key)
        ordered.extend(deferred)
    selected = ordered[args.offset:args.offset+args.limit if args.limit else None]
    if not selected:
        print("No candidates in the requested range.")
        return
    out = root / f"primary_duplicate_review_{args.offset:04d}_{len(selected):04d}"
    out.mkdir(exist_ok=False)
    records = []
    for start in range(0, len(selected), 4):
        batch = selected[start:start+4]
        canvas = Image.new("RGB", (1040, 40 + 410*len(batch)), "white")
        draw = ImageDraw.Draw(canvas)
        draw.text((15, 10), "Primary dataset | Candidate pairs for manual review",
                  fill="black", font=FONT)
        for j, row in enumerate(batch):
            pair_id = args.offset + start + j + 1
            y = 40 + j*410
            draw.text((15, y),
                      f"Pair {pair_id:04d} | pHash distance = {row['phash_distance']}",
                      fill="black", font=FONT)
            draw_panel(canvas, draw, row, root, "a", 15, y+28)
            draw_panel(canvas, draw, row, root, "b", 535, y+28)
            draw.line((15, y+405, 1025, y+405), fill="#999999")
            records.append({"pair_id": pair_id, **row, "manual_decision": "",
                            "notes": ""})
        canvas.save(out / f"review_{args.offset+start+1:04d}.jpg",
                    quality=93, subsampling=0)
    with (out/"review_manifest.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(f"Primary cross-split candidate pairs: {len(rows)}")
    print(f"Pairs selected: {len(selected)}")
    print(f"Review sheets: {(len(selected)+3)//4}")
    print(f"Saved to: {out}")
    print("No dataset images or labels modified.")

if __name__ == "__main__":
    main()
