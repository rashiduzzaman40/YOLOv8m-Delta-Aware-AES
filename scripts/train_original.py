"""12 controlled YOLOv8m runs on Screened Dataset 1 (Windows).
Run --dry-run first; then run with no arguments, or select --method and --seed.
No test-set metrics are used to decide when to stop training.
"""
from __future__ import annotations
import argparse
import csv
import gc
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

# Set before importing torch / Ultralytics, as in the original script.
os.environ['PIN_MEMORY'] = 'False'

ROOT =Path(r'D:\Research_Program')
DATA_ROOT = ROOT / 'Dataset_1_screened'
PROJECT = ROOT / 'runs' / 'screened_dataset1_yolov8m'
MODEL = 'yolov8m.pt'
EXPECTED_VERSION = '8.3.232'
METHODS = ('ses', 'fes_delta', 'aes', 'fixed22_delta')
NAMES = dict(zip(METHODS, ('SES', 'FES-Delta', 'AES', 'Fixed-22-Delta')))
SEEDS = (42, 123, 2026)
MAX_EPOCHS = 300
DELTA = 0.0005
PROTECTION = 50
EXPECTED_IMAGES = {'train': 14140, 'val': 1823, 'test': 1527}
EXPECTED_LABELS = {'train': (11912, 11913), 'val': (1604, 1560), 'test': (1348, 1297)}
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}
TRAIN_ARGS = dict(epochs=300, batch=16, imgsz=640, device=0, workers=0,
                  optimizer='AdamW', lr0=0.001, lrf=0.01, momentum=0.937,
                  weight_decay=0.0005, warmup_epochs=3.0, cos_lr=False,
                  mosaic=1.0, mixup=0.0, copy_paste=0.0, close_mosaic=10,
                  deterministic=True, amp=True, val=True, save=True, plots=True,
                  exist_ok=False, resume=False)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def resolve_data(value):
    if value:
        p = Path(value).resolve()
    else:
        candidates = [DATA_ROOT / 'data_screened.yaml', DATA_ROOT / 'data_screened.yaml']
        p = next((x for x in candidates if x.is_file()), candidates[0]).resolve()
    if not p.is_file():
        raise FileNotFoundError(f'Dataset YAML not found: {p}. Use --data to specify it.')
    return p


def preflight(data: Path):
    import yaml
    cfg = yaml.safe_load(data.read_text(encoding='utf-8-sig'))
    names = cfg['names']
    if isinstance(names, dict):
        names = [names.get(i, names.get(str(i))) for i in range(len(names))]
    if [str(n).lower().replace('-', '_').replace(' ', '_') for n in names] != ['helmet', 'no_helmet']:
        raise ValueError(f'Expected exactly class 0 Helmet and class 1 No_Helmet; got {names}')
    if int(cfg.get('nc', 2)) != 2:
        raise ValueError('Expected nc=2')
    # The screened preparation script emits an absolute root and image folders.
    root = Path(cfg.get('path') or data.parent)
    if not root.is_absolute():
        raise ValueError('Use an absolute path: in the dataset YAML to avoid ambiguous roots.')
    print(f'Checking screened dataset: {data}', flush=True)
    for split, expected in EXPECTED_IMAGES.items():
        img_dir = root / cfg[split]
        label_dir = root / 'labels' / split
        if img_dir.resolve() != (root / 'images' / split).resolve():
            raise ValueError(f'Expected images/{split}; got {img_dir}')
        if not img_dir.is_dir() or not label_dir.is_dir():
            raise FileNotFoundError(f'Missing images or labels for {split}: {img_dir}, {label_dir}')
        images = sorted(p for p in img_dir.rglob('*') if p.is_file() and p.suffix.lower() in EXTENSIONS)
        if len(images) != expected:
            raise ValueError(f'{split}: expected {expected} images; found {len(images)}')
        counts = Counter()
        for img in images:
            label = label_dir / img.relative_to(img_dir).with_suffix('.txt')
            for line in label.read_text(encoding='utf-8-sig').splitlines():
                if not line.strip():
                    continue
                tokens = line.split()
                if len(tokens) != 5 or tokens[0] not in ('0', '1'):
                    raise ValueError(f'Invalid two-class bounding box: {label}: {line}')
                coords = [float(x) for x in tokens[1:]]
                if not all(math.isfinite(x) and 0 <= x <= 1 for x in coords) or min(coords[2:]) <= 0:
                    raise ValueError(f'Invalid normalized coordinates: {label}: {line}')
                counts[int(tokens[0])] += 1
        actual = (counts[0], counts[1])
        if actual != EXPECTED_LABELS[split]:
            raise ValueError(f'{split}: expected label counts {EXPECTED_LABELS[split]}, got {actual}')
        print(f'  {split}: {len(images)} images, Helmet={actual[0]}, No_Helmet={actual[1]}', flush=True)
    print('Dataset counts and label format verified (not a new duplicate audit).', flush=True)


def patience_at(method: str, epoch: int) -> int:
    if method == 'fixed22_delta':
        return 22
    if method in ('ses', 'fes_delta') or epoch <= PROTECTION:
        return 30
    progress = min(1.0, max(0.0, (epoch - PROTECTION) / (MAX_EPOCHS - PROTECTION)))
    return max(12, round(30 - progress * (30 - 12)))


class EpochMonitor:
    """Per-run callback. SES is observation only; other methods set trainer.stop."""
    def __init__(self, method: str):
        self.method = method
        self.best = -math.inf
        self.best_epoch = 0
        self.last_epoch = 0
        self.stop_epoch = None

    def step(self, epoch, fitness):
        if not math.isfinite(fitness):
            raise ValueError(f'Non-finite validation fitness at epoch {epoch}')
        custom = self.method != 'ses'
        improved = fitness > self.best + (DELTA if custom else 0.0)
        if improved:
            self.best, self.best_epoch = fitness, epoch
        wait = epoch - self.best_epoch
        patience = patience_at(self.method, epoch)
        requested = custom and epoch >= PROTECTION and wait >= patience
        self.last_epoch = epoch
        if requested:
            self.stop_epoch = epoch
        return improved, wait, patience, requested

    def __call__(self, trainer):
        epoch = int(trainer.epoch) + 1
        # Some Ultralytics versions invoke this callback again during final validation.
        if epoch <= self.last_epoch:
            return
        fitness = float(trainer.fitness)
        improved, wait, patience, requested = self.step(epoch, fitness)
        metrics = trainer.metrics or {}
        path = Path(trainer.save_dir) / 'stopping_trace.csv'
        new = not path.exists()
        with path.open('a', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            if new:
                w.writerow(['epoch','fitness','mAP50','mAP50_95','best_fitness','best_epoch',
                            'patience','epochs_without_improvement','improvement','custom_stop_requested',
                            'trainer_stop_before_callback'])
            w.writerow([epoch, fitness, metrics.get('metrics/mAP50(B)'),
                        metrics.get('metrics/mAP50-95(B)'), self.best, self.best_epoch,
                        patience, wait, improved, requested, bool(trainer.stop)])
        if self.method != 'ses':
            print(f'[{NAMES[self.method]}] epoch={epoch} fitness={fitness:.8f} '
                  f'best_epoch={self.best_epoch} wait={wait} patience={patience}', flush=True)
            if requested:
                trainer.stop = True
                print(f'Custom early stopping requested at epoch {epoch}', flush=True)
        # SES trace best is a strict raw-improvement observation, not native stopper state.


def run_name(method, seed):
    return f'helmet_yolov8m_{method}_screened_seed{seed}'


def write_json(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def cleanup():
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def read_completed(project, method, seed):
    p = project / 'train' / run_name(method, seed) / 'research_experiment_metadata.json'
    if not p.is_file():
        return None
    m = json.loads(p.read_text(encoding='utf-8'))
    return m if m.get('status') == 'complete' else None


def rebuild_summary(project):
    fields = ['method','seed','epochs_completed','stop_epoch','meaningful_best_epoch',
              'best_meaningful_fitness','training_time_hours','test_precision','test_recall',
              'test_mAP50','test_mAP50_95','helmet_AP50','no_helmet_AP50','run_dir','best_weights']
    out = project / 'screened_dataset1_summary.csv'
    tmp = out.with_suffix('.tmp')
    project.mkdir(parents=True, exist_ok=True)
    with tmp.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for method in METHODS:
            for seed in SEEDS:
                m = read_completed(project, method, seed)
                if m:
                    t = m['clean_test']
                    row = {k: m.get(k) for k in fields}
                    row.update(test_precision=t['precision'], test_recall=t['recall'],
                               test_mAP50=t['map50'], test_mAP50_95=t['map5095'],
                               helmet_AP50=t['helmet_ap50'], no_helmet_AP50=t['no_helmet_ap50'])
                    w.writerow(row)
    tmp.replace(out)


def run_one(args, data, project):
    import torch
    import ultralytics
    from ultralytics import YOLO
    method, seed = args.method, args.seed
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is not available. Activate your original GPU training environment.')
    if ultralytics.__version__ != EXPECTED_VERSION and not args.allow_version_mismatch:
        raise RuntimeError(f'Ultralytics {ultralytics.__version__}; expected {EXPECTED_VERSION}. '
                           'Use the original environment, or deliberately pass --allow-version-mismatch.')
    name = run_name(method, seed)
    run_dir = project / 'train' / name
    test_dir = project / 'test' / name
    if run_dir.exists() or test_dir.exists():
        raise FileExistsError(f'Run or test directory already exists: {run_dir} / {test_dir}. '
                              'Preserve incomplete folders elsewhere before a fresh run; do not resume custom ES blindly.')
    print(f'\n=== {NAMES[method]} | seed {seed} | GPU {torch.cuda.get_device_name(0)} ===', flush=True)
    model = YOLO(args.model)
    # Each experiment starts from identical pretrained weights, not a previous run's checkpoint.
    checkpoint = Path(model.ckpt_path).resolve()
    weights_hash = sha256(checkpoint)
    monitor = EpochMonitor(method)
    model.add_callback('on_fit_epoch_end', monitor)
    kwargs = dict(TRAIN_ARGS, data=str(data), seed=seed, project=str(project / 'train'),
                  name=name, patience=30 if method == 'ses' else 0)
    start = time.perf_counter()
    model.train(**kwargs)
    seconds = time.perf_counter() - start
    actual_dir = Path(model.trainer.save_dir).resolve()
    if actual_dir != run_dir.resolve():
        raise RuntimeError(f'Unexpected run directory: {actual_dir}')
    with (run_dir / 'results.csv').open(newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    epochs = len(rows)
    if not 1 <= epochs <= MAX_EPOCHS or monitor.last_epoch != epochs:
        raise RuntimeError(f'Inconsistent epoch counts: results={epochs}, callback={monitor.last_epoch}')
    if method != 'ses' and epochs < MAX_EPOCHS and monitor.stop_epoch != epochs:
        raise RuntimeError('Custom run ended without the expected early-stop condition.')
    best = run_dir / 'weights' / 'best.pt'
    if not best.is_file():
        raise FileNotFoundError(best)
    meta = dict(status='trained', method=NAMES[method], method_key=method, seed=seed,
                data=str(data), data_yaml_sha256=sha256(data), model=args.model,
                pretrained_checkpoint=str(checkpoint), pretrained_sha256=weights_hash,
                ultralytics=ultralytics.__version__, torch=str(torch.__version__),
                cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
                python=sys.version, platform=platform.platform(), training_arguments=kwargs,
                max_epochs=MAX_EPOCHS, min_delta=None if method=='ses' else DELTA,
                stopping_protection_epochs=None if method=='ses' else PROTECTION,
                standard_patience=30 if method=='ses' else None,
                fixed_patience={'fes_delta':30,'fixed22_delta':22}.get(method),
                adaptive_initial_patience=30 if method=='aes' else None,
                adaptive_min_patience=12 if method=='aes' else None,
                epochs_completed=epochs, stop_epoch=epochs,
                meaningful_best_epoch=None if method=='ses' else monitor.best_epoch,
                best_meaningful_fitness=None if method=='ses' else monitor.best,
                custom_stop_requested_epoch=monitor.stop_epoch,
                training_time_hours=seconds/3600, run_dir=str(run_dir), best_weights=str(best))
    meta_path = run_dir / 'research_experiment_metadata.json'
    write_json(meta_path, meta)
    del model
    cleanup()
    # Preserve the original test evaluation settings; no test-driven stopping.
    test_model = YOLO(str(best))
    metrics = test_model.val(data=str(data), split='test', imgsz=640, batch=16,
                             device=0, workers=0, plots=True,
                             project=str(project / 'test'), name=name, exist_ok=False)
    box = metrics.box
    per_class = {int(i): float(a) for i, a in zip(box.ap_class_index, box.ap50)}
    if set(per_class) != {0, 1}:
        raise RuntimeError(f'Expected both test classes in AP output, got {per_class}')
    meta['clean_test'] = dict(precision=float(box.mp), recall=float(box.mr),
                              map50=float(box.map50), map5095=float(box.map),
                              helmet_ap50=per_class[0], no_helmet_ap50=per_class[1])
    meta['status'] = 'complete'
    write_json(meta_path, meta)
    rebuild_summary(project)
    print(f'COMPLETED: {name} | {epochs} epochs | {seconds/3600:.3f} hours', flush=True)
    print(json.dumps(meta['clean_test'], indent=2), flush=True)
    del test_model
    cleanup()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', help='Explicit screened dataset YAML path')
    p.add_argument('--project', default=str(PROJECT))
    p.add_argument('--model', default=MODEL, help='Original yolov8m.pt path')
    p.add_argument('--method', choices=METHODS)
    p.add_argument('--seed', type=int, choices=SEEDS)
    p.add_argument('--dry-run', action='store_true', help='Check dataset and print run plan; no training')
    p.add_argument('--allow-version-mismatch', action='store_true')
    args = p.parse_args()
    if (args.method is None) != (args.seed is None):
        p.error('Specify both --method and --seed, or neither to run all 12.')
    data = resolve_data(args.data)
    project = Path(args.project).resolve()
    preflight(data)
    plan = [(args.method, args.seed)] if args.method else [(m,s) for m in METHODS for s in SEEDS]
    for i, (m,s) in enumerate(plan,1):
        print(f'{i:2}/{len(plan)}: {NAMES[m]} | seed {s} | {run_name(m,s)}', flush=True)
    if args.dry_run:
        return
    if args.method:
        done = read_completed(project, args.method, args.seed)
        if done:
            if done['data'] != str(data) or done['data_yaml_sha256'] != sha256(data) or done['model'] != args.model:
                raise RuntimeError('Completed run uses different data or model argument; use a new project directory.')
            if not Path(done['best_weights']).is_file():
                raise FileNotFoundError(done['best_weights'])
            print('Already complete; skipping. No files overwritten.', flush=True)
            rebuild_summary(project)
        else:
            run_one(args, data, project)
        return
    # One isolated process per run; frees GPU memory and stops on errors.
    for m,s in plan:
        cmd = [sys.executable, '-u', str(Path(__file__).resolve()), '--method', m, '--seed', str(s),
               '--data', str(data), '--project', str(project), '--model', args.model]
        if args.allow_version_mismatch:
            cmd.append('--allow-version-mismatch')
        subprocess.run(cmd, check=True)
    print(f'All 12 runs complete. Summary: {project / "screened_dataset1_summary.csv"}', flush=True)


if __name__ == '__main__':
    main()
