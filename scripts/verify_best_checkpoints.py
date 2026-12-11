"""Verify trusted local YOLOv8m best checkpoints; no training or inference."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import torch

METHODS = ('ses', 'fes_delta', 'aes', 'fixed22_delta')
SEEDS = (42, 123, 2026)
DEFAULT_ROOT = r'D:\Research_Program\runs\screened_dataset1_yolov8m\train'


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def state_sha256(state):
    """Hash names, dtypes, shapes, and exact stored tensor bytes in sorted order."""
    digest = hashlib.sha256()
    numel = 0
    for name in sorted(state):
        tensor = state[name]
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f'Non-tensor state entry: {name}')
        t = tensor.detach().cpu().contiguous()
        header = json.dumps([name, str(t.dtype), list(t.shape)],
                            ensure_ascii=True, separators=(',', ':')).encode('utf-8')
        data = t.reshape(-1).view(torch.uint8).numpy().tobytes()
        digest.update(len(header).to_bytes(8, 'big'))
        digest.update(header)
        digest.update(len(data).to_bytes(8, 'big'))
        digest.update(data)
        numel += t.numel()
    return digest.hexdigest(), len(state), numel


def inspect(path):
    # Only load checkpoints you created or trust. Pickle can execute code.
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    if not isinstance(checkpoint, dict):
        raise TypeError('Expected an Ultralytics checkpoint dictionary')
    key = 'ema' if checkpoint.get('ema') is not None else 'model'
    model = checkpoint.get(key)
    if not isinstance(model, torch.nn.Module):
        raise TypeError(f'Expected a torch module in checkpoint[{key!r}]')
    fingerprint, tensors, elements = state_sha256(model.state_dict())
    return dict(file_sha256=file_sha256(path), state_sha256=fingerprint,
                state_source=key, model_class=type(model).__module__ + '.' + type(model).__qualname__,
                tensors=tensors, state_elements=elements,
                stored_epoch=checkpoint.get('epoch'), status='OK', error='')


def write_csv(path, rows, fields):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path(DEFAULT_ROOT))
    p.add_argument('--out', type=Path, default=Path('checkpoint_verification'))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    fields = ['method', 'seed', 'path', 'file_sha256', 'state_sha256', 'state_source',
              'model_class', 'tensors', 'state_elements', 'stored_epoch', 'status', 'error']
    for method in METHODS:
        for seed in SEEDS:
            path = args.root / f'helmet_yolov8m_{method}_screened_seed{seed}' / 'weights' / 'best.pt'
            row = dict(method=method, seed=seed, path=str(path))
            try:
                row.update(inspect(path))
            except Exception as exc:
                row.update(status='ERROR', error=f'{type(exc).__name__}: {exc}')
            rows.append(row)
            print(f'{method:14s} seed {seed:4d}: {row["status"]} {row.get("error", "")}', flush=True)
    write_csv(args.out / 'checkpoint_hashes.csv', rows, fields)
    lookup = {(r['method'], r['seed']): r for r in rows}
    pairs = []
    lines = ['Best checkpoint verification', f'PyTorch: {torch.__version__}', f'Root: {args.root}',
             f'Checkpoints successfully loaded: {sum(r["status"] == "OK" for r in rows)}/12']
    for seed in SEEDS:
        a = lookup['ses', seed]
        for method in METHODS[1:]:
            b = lookup[method, seed]
            valid = a['status'] == b['status'] == 'OK'
            same_file = a['file_sha256'] == b['file_sha256'] if valid else ''
            same_state = a['state_sha256'] == b['state_sha256'] if valid else ''
            same_class = a['model_class'] == b['model_class'] if valid else ''
            status = ('IDENTICAL_STATE' if same_state and same_class else 'DIFFERENT_STATE_OR_CLASS') if valid else 'UNVERIFIED'
            pairs.append(dict(seed=seed, reference='ses', method=method, same_file=same_file,
                              same_model_state=same_state, same_model_class=same_class, status=status))
            lines.append(f'Seed {seed}: SES vs {method}: {status}; same file={same_file}')
    write_csv(args.out / 'checkpoint_comparison.csv', pairs,
              ['seed', 'reference', 'method', 'same_file', 'same_model_state', 'same_model_class', 'status'])
    n = sum(r['status'] == 'IDENTICAL_STATE' for r in pairs)
    errors = [r for r in rows if r['status'] != 'OK']
    lines += [f'Identical model-state and class comparisons: {n}/9',
              'Overall: ' + ('INCOMPLETE' if errors else 'ALL MATCH' if n == 9 else 'DIFFERENCES FOUND'),
              'Scope: exact stored tensor values, names, shapes, dtypes and model class; no test inference or architecture equivalence proof.',
              'Stored epoch may be -1 after checkpoint stripping. Do not use it to infer best epoch.']
    lines += [f'ERROR {r["method"]} seed {r["seed"]}: {r["error"]}' for r in errors]
    report = '\n'.join(lines) + '\n'
    (args.out / 'checkpoint_verification_report.txt').write_text(report, encoding='utf-8')
    print('\n' + report)
    print(f'Outputs: {args.out.resolve()}')
    return 1 if errors else 0


if __name__ == '__main__':
    sys.exit(main())
