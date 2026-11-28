"""Primary dataset conservative cross-split candidate exclusion. Dry run by default; preserves original data and all training images."""
import argparse
import csv
import shutil
from collections import Counter
from pathlib import Path
import yaml

ROOT = Path(r'D:\Research_Program')
PRIMARY = 'Dataset_1_Two_Class'
PRIORITY = {'train': 0, 'val': 1, 'test': 2}
FOLDERS = {'train': 'train', 'val': 'val', 'test': 'test'}
EXT = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}
NAMES = ['Helmet', 'No_Helmet']
EXPECTED = {'train': 14140, 'val': 1999, 'test': 1677}


def exclusion_plan(rows):
    """Retain all training images. Exclude later-split endpoints of ALL flagged edges."""
    exclude = {}
    for r in rows:
        if r['relationship'] != 'cross_split_'+PRIMARY:
            continue
        if r['dataset_a'] != PRIMARY or r['dataset_b'] != PRIMARY:
            raise ValueError(f'Unexpected dataset: {r}')
        a, b = r['split_a'], r['split_b']
        if a == b:
            raise ValueError(f'Unexpected same-split edge: {r}')
        k = 'a' if PRIORITY[a] > PRIORITY[b] else 'b'
        exclude[r['path_'+k]] = 'cross_split_candidate'
    for r in rows:
        if r['relationship'] == 'cross_split_'+PRIMARY:
            assert r['path_a'] in exclude or r['path_b'] in exclude, r
    return exclude


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true', help='Create a new screened copy after preflight')
    args = parser.parse_args()
    source = ROOT / 'Dataset_clean_grouped_v2'
    target = ROOT / 'Dataset_1_screened'
    with (ROOT / 'near_duplicate_candidates.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    exclude = exclusion_plan(rows)
    # Resolve paths for Windows path matching; refuse stale reports.
    exclude = {Path(p).resolve(): reason for p, reason in exclude.items()}
    all_images = {}
    for split, folder in FOLDERS.items():
        image_dir = source / 'images' / folder
        if not image_dir.is_dir():
            raise FileNotFoundError(image_dir)
        images = sorted(p.resolve() for p in image_dir.rglob('*') if p.is_file() and p.suffix.lower() in EXT)
        if len(images) != EXPECTED[split]:
            raise ValueError(f'{split}: expected {EXPECTED[split]} images; found {len(images)}. Check source version.')
        all_images.update({p: split for p in images})
    for r in rows:
        for k in 'ab':
            if r['dataset_'+k] == PRIMARY:
                p = Path(r['path_'+k]).resolve()
                if all_images.get(p) != r['split_'+k]:
                    raise ValueError(f'Stale candidate path or split: {p}')
    if not set(exclude).issubset(all_images):
        raise ValueError('Exclusion list contains paths outside source dataset.')
    with (source/'data_clean.yaml').open(encoding='utf-8-sig') as f:
        config = yaml.safe_load(f)
    names = config['names']
    if isinstance(names, dict):
        names = [names[i] if i in names else names[str(i)] for i in range(len(names))]
    if [str(n).lower().replace('-', '_').replace(' ', '_') for n in names] != ['helmet', 'no_helmet']:
        raise ValueError(f'Unexpected classes: {names}')
    stats = {s: Counter() for s in FOLDERS}
    kept = Counter()
    excluded = Counter()
    files = []
    for img, split in all_images.items():
        if img in exclude:
            excluded[split] += 1
            continue
        folder = FOLDERS[split]
        rel = img.relative_to((source/'images'/folder).resolve())
        label = source/'labels'/folder/rel.with_suffix('.txt')
        if not label.is_file():
            raise FileNotFoundError(label)
        for line in label.read_text(encoding='utf-8-sig').splitlines():
            if not line.strip():
                continue
            tokens = line.split()
            if len(tokens) != 5 or int(tokens[0]) not in range(2):
                raise ValueError(f'Invalid detection label: {label}')
            coords = [float(t) for t in tokens[1:]]
            if not all(0 <= v <= 1 for v in coords) or min(coords[2:]) <= 0:
                raise ValueError(f'Invalid normalized coordinates: {label}')
            stats[split][int(tokens[0])] += 1
        kept[split] += 1
        files.append((img, label, folder, rel))
    print('CONSERVATIVE SCREENING PLAN (candidates are not confirmed duplicates)')
    print('Exclusion reasons:', dict(Counter(exclude.values())))
    total = Counter()
    for split in FOLDERS:
        print(f'\n{split.upper()}: kept {kept[split]}, excluded {excluded[split]}')
        for i, name in enumerate(names):
            print(f'  {name}: {stats[split][i]}')
        print('  Instances:', sum(stats[split].values()))
        total.update(stats[split])
    print('\nTotal images:', sum(kept.values()), '| excluded:', sum(excluded.values()))
    print('Total instances:', sum(total.values()))
    print('Total class counts:', {name: total[i] for i,name in enumerate(names)})
    if not args.apply:
        print('\nDRY RUN: no files changed. Review counts before using --apply.')
        return
    if target.exists():
        raise FileExistsError(f'Refusing to overwrite {target}')
    staging = target.with_name(target.name + '_building')
    if staging.exists():
        raise FileExistsError(f'Refusing to overwrite {staging}')
    staging.mkdir()
    try:
        for img, label, folder, rel in files:
            dst = staging/'images'/folder/rel
            lab = staging/'labels'/folder/rel.with_suffix('.txt')
            dst.parent.mkdir(parents=True, exist_ok=True)
            lab.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(img, dst)
            shutil.copy2(label, lab)
        config.update(path=str(target), train='images/train', val='images/val', test='images/test', nc=2, names=names)
        (staging/'data_clean.yaml').write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
        with (staging/'screening_exclusions.csv').open('w', encoding='utf-8-sig', newline='') as f:
            w = csv.writer(f)
            w.writerow(['source_image', 'split', 'reason'])
            for p, reason in sorted(exclude.items(), key=lambda x: str(x[0])):
                w.writerow([str(p), all_images[p], reason])
        staging.rename(target)
    except Exception:
        print('Copy interrupted; original data unchanged. Inspect staging folder:', staging)
        raise
    print('\nCreated:', target)
    print('Original datasets unchanged. Re-run exact and near-duplicate audits against this copy.')

if __name__ == '__main__':
    main()
