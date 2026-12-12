#!/usr/bin/env python3
"""Offline fixed-patience replay of Screened Dataset 1. Python 3.9+; standard library only."""
import argparse
import csv
import hashlib
import io
import json
import math
import statistics
import zipfile
from pathlib import Path

SEEDS = (42, 123, 2026)
PATIENCES = (10, 15, 20, 22, 25, 30)
DELTA = 0.0005
PROTECTION = 50
MAX_EPOCHS = 300


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(z, path):
    return [{k.strip(): v for k, v in row.items()} for row in
            csv.DictReader(io.StringIO(z.read(path).decode('utf-8-sig')))]


def metadata(z, method, seed):
    base = f'evidence/{method}_seed{seed}/'
    m = json.loads(z.read(base + 'research_experiment_metadata.json'))
    require(m['status'] == 'complete' and m['method_key'] == method and m['seed'] == seed,
            f'Wrong run metadata: {base}')
    require(m['max_epochs'] == MAX_EPOCHS and 'Dataset_1_screened' in m['data'],
            f'Unexpected dataset or budget: {base}')
    return m


def active_patience(epoch, fixed):
    if fixed is not None:
        return fixed
    if epoch <= PROTECTION:
        return 30
    progress = (epoch - PROTECTION) / (MAX_EPOCHS - PROTECTION)
    return max(12, round(30 - progress * 18))


def replay(values, fixed):
    best, best_epoch = -math.inf, 0
    for epoch, fitness in enumerate(values, 1):
        if fitness > best + DELTA:
            best, best_epoch = fitness, epoch
        if epoch >= PROTECTION and epoch - best_epoch >= active_patience(epoch, fixed):
            return epoch, best_epoch, best, 'patience'
        if epoch == MAX_EPOCHS:
            return epoch, best_epoch, best, 'budget'
    # No inference beyond the observed SES trace.
    return None, best_epoch, best, 'unresolved_trace_ended'


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive', required=True, type=Path)
    p.add_argument('--out', type=Path, default=Path('fixed_patience_analysis'))
    args = p.parse_args()
    require(args.archive.is_file(), f'Archive not found: {args.archive}')
    require(not args.out.exists(), f'Output folder already exists: {args.out}; choose a new --out folder.')
    rows, checks = [], []
    dataset_hashes, pretrained_hashes = set(), set()
    with zipfile.ZipFile(args.archive) as z:
        require(z.testzip() is None, 'ZIP integrity check failed')
        for seed in SEEDS:
            m = metadata(z, 'ses', seed)
            dataset_hashes.add(m['data_yaml_sha256'])
            pretrained_hashes.add(m['pretrained_sha256'])
            base = f'evidence/ses_seed{seed}/'
            trace = read_csv(z, base + 'stopping_trace.csv')
            results = read_csv(z, base + 'results.csv')
            values = [float(r['fitness']) for r in trace]
            n = len(values)
            require(0 < n <= MAX_EPOCHS and n == m['stop_epoch'] == m['epochs_completed'] == len(results),
                    f'SES length mismatch: {seed}')
            require([int(r['epoch']) for r in trace] == list(range(1, n + 1)) == [int(r['epoch']) for r in results],
                    f'Invalid epoch sequence: {seed}')
            require(all(math.isfinite(v) and 0 <= v <= 1 for v in values), 'Invalid fitness')
            require(values == [float(r['metrics/mAP50-95(B)']) for r in results], f'Fitness mismatch: {seed}')
            peak = max(values)
            peak_epoch = values.index(peak) + 1
            for method, fixed in [('SES (measured)', None)] + [(f'Fixed-{x}-Delta', x) for x in PATIENCES] + [('AES', None)]:
                if method == 'SES (measured)':
                    stop, be, bf, reason = n, None, None, 'measured_SES'
                else:
                    stop, be, bf, reason = replay(values, fixed)
                # Validate policies that also have real training runs.
                actual_key = {'AES':'aes', 'Fixed-22-Delta':'fixed22_delta', 'Fixed-30-Delta':'fes_delta'}.get(method)
                actual = None
                if actual_key:
                    am = metadata(z, actual_key, seed)
                    dataset_hashes.add(am['data_yaml_sha256'])
                    pretrained_hashes.add(am['pretrained_sha256'])
                    require(am['min_delta'] == DELTA and am['stopping_protection_epochs'] == PROTECTION,
                            f'Custom setting mismatch: {actual_key}, {seed}')
                    actual = am['stop_epoch']
                    actual_trace = read_csv(z, f'evidence/{actual_key}_seed{seed}/stopping_trace.csv')
                    require(len(actual_trace) == actual and [int(r['epoch']) for r in actual_trace] == list(range(1, actual+1)), 'Custom trace length/epoch mismatch')
                    require([float(r['fitness']) for r in actual_trace] == values[:actual], f'Shared trace mismatch: {actual_key}, {seed}')
                    require(stop == actual, f'Replay mismatch: {actual_key}, {seed}: {stop} vs {actual}')
                    checks.append(f'{method}, seed {seed}: replay = measured epoch {actual}; shared fitness trace matches.')
                retained = max(values[:stop]) if stop is not None else None
                loss = round(peak - retained, 10) if retained is not None else None
                rows.append(dict(method=method, seed=seed, evaluation='measured' if reason == 'measured_SES' else 'offline_replay',
                                 stop_epoch=stop, status=reason, available_SES_epochs=n,
                                 SES_peak_epoch=peak_epoch, SES_peak_fitness=peak,
                                 best_recorded_fitness_at_stop=retained,
                                 first_epoch_of_retained_peak=values[:stop].index(retained)+1 if retained is not None else None,
                                 fitness_loss_vs_SES=loss,
                                 full_SES_peak_retained=(loss == 0) if loss is not None else None,
                                 meaningful_best_epoch=be, meaningful_best_fitness=bf,
                                 epochs_saved_vs_SES=n-stop if stop is not None else None,
                                 reduction_vs_SES_pct=(n-stop)/n*100 if stop is not None else None,
                                 measured_custom_stop_epoch=actual))
    require(len(dataset_hashes) == len(pretrained_hashes) == 1, 'Dataset YAML or pretrained hash differs across runs')
    summary = []
    baseline = statistics.mean(r['stop_epoch'] for r in rows if r['method'] == 'SES (measured)')
    for method in dict.fromkeys(r['method'] for r in rows):
        group = [r for r in rows if r['method'] == method]
        resolved = [r for r in group if r['stop_epoch'] is not None]
        complete = len(resolved) == len(SEEDS)
        stops = [r['stop_epoch'] for r in resolved]
        losses = [r['fitness_loss_vs_SES'] for r in resolved]
        summary.append(dict(method=method, resolved_seeds=len(resolved), total_seeds=len(SEEDS),
                            **{f'stop_seed_{s}':next(r['stop_epoch'] for r in group if r['seed']==s) for s in SEEDS},
                            mean_epochs=statistics.mean(stops) if complete else None,
                            sample_sd_epochs=statistics.stdev(stops) if complete else None,
                            reduction_vs_mean_SES_pct=(baseline-statistics.mean(stops))/baseline*100 if complete else None,
                            mean_best_recorded_fitness=statistics.mean(r['best_recorded_fitness_at_stop'] for r in resolved) if complete else None,
                            mean_fitness_loss=statistics.mean(losses) if complete else None,
                            max_fitness_loss=max(losses) if complete else None,
                            seeds_retaining_full_SES_peak=sum(r['full_SES_peak_retained'] for r in resolved)))
    args.out.mkdir(parents=True, exist_ok=False)
    write_csv(args.out/'fixed_patience_seedwise.csv', rows)
    write_csv(args.out/'fixed_patience_summary.csv', summary)
    write_csv(args.out/'validation_fitness_retention.csv', [{k:r[k] for k in ('method','seed','status','stop_epoch','SES_peak_epoch','SES_peak_fitness','best_recorded_fitness_at_stop','fitness_loss_vs_SES','full_SES_peak_retained')} for r in rows])
    report = [
        'Fixed-patience sensitivity analysis — offline replay',
        'Source archive SHA-256: '+hashlib.sha256(args.archive.read_bytes()).hexdigest(),
        f'Seeds: {SEEDS}; delta={DELTA}; protection={PROTECTION}; budget={MAX_EPOCHS}.',
        '21 replay evaluations + 3 measured SES reference rows.',
        'Strict meaningful improvement: fitness > best + delta. The raw highest recorded fitness is distinct from the meaningful best.',
        'Validation: archive integrity; metadata, epoch sequences and fitness columns; common dataset YAML and pretrained hashes.',
        'Dataset YAML hash is not a hash of the full dataset.',
        *checks,
        'All nine measured custom stopping epochs match replay.',
        'Unresolved replays are not extrapolated; aggregate means are blank unless all three seeds resolve.',
        'Recorded precision only; no new training, checkpoint selection, test evaluation or timing measurement.',
        'Fitness loss uses the SES peak minus the maximum recorded fitness up to the replay stop, on a 0–1 scale.',
        'Retention does not prove identical test accuracy or checkpoint weights for untrained settings.',
        '',
        'Method | mean epochs | mean fitness loss | peak retained (seeds)',
    ]
    for r in summary:
        report.append(f"{r['method']} | {r['mean_epochs']} | {r['mean_fitness_loss']} | {r['seeds_retaining_full_SES_peak']}/{r['total_seeds']}")
    (args.out/'analysis_report.txt').write_text('\n'.join(report)+'\n',encoding='utf-8')
    print('\n'.join(report))
    print(f'Outputs: {args.out.resolve()}')


if __name__ == '__main__':
    main()
