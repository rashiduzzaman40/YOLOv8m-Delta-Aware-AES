#!/usr/bin/env python3
"""Factorial component ablation on recorded screened SES trajectories. Standard library only."""
import argparse
import csv
import hashlib
import io
import json
import math
import statistics
import zipfile
from pathlib import Path
from itertools import product

SEEDS = (42, 123, 2026)
DELTA = 0.0005
PROTECTION = 50  # independent of eligibility gate; fixed schedule anchor
MAX_EPOCHS = 300
# order: adaptive, positive delta, protection gate
CONFIGS = dict(zip((f'A{i}' for i in range(1,9)), product((False,True), repeat=3)))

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


def replay(values, adaptive, delta_on, gate):
    best, best_epoch = -math.inf, 0
    delta = DELTA if delta_on else 0.0
    for epoch, fitness in enumerate(values, 1):
        if fitness > best + delta:
            best, best_epoch = fitness, epoch
        if (not gate or epoch >= PROTECTION) and epoch - best_epoch >= active_patience(epoch, None if adaptive else 30):
            return epoch, best_epoch, best, 'patience'
        if epoch == MAX_EPOCHS:
            return epoch, best_epoch, best, 'budget'
    return None, best_epoch, best, 'unresolved_trace_ended'


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def load_run(z, method, seed):
    m = metadata(z, method, seed)
    base = f'evidence/{method}_seed{seed}/'
    trace = read_csv(z, base + 'stopping_trace.csv')
    results = read_csv(z, base + 'results.csv')
    values = [float(r['fitness']) for r in trace]
    n = len(values)
    require(0 < n <= MAX_EPOCHS and n == m['stop_epoch'] == m['epochs_completed'] == len(results), f'Length mismatch: {base}')
    require([int(r['epoch']) for r in trace] == list(range(1,n+1)) == [int(r['epoch']) for r in results], f'Epoch sequence mismatch: {base}')
    require(all(math.isfinite(v) and 0 <= v <= 1 for v in values), f'Invalid fitness: {base}')
    require(values == [float(r['metrics/mAP50-95(B)']) for r in results], f'Fitness mismatch: {base}')
    return m, values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', required=True, type=Path)
    parser.add_argument('--out', type=Path, default=Path('component_ablation_results'))
    args = parser.parse_args()
    require(args.archive.is_file(), f'Archive not found: {args.archive}')
    require(not args.out.exists(), f'Output folder already exists: {args.out}; choose a new --out folder.')
    rows, checks, refs = [], [], {}
    dh, ph = set(), set()
    with zipfile.ZipFile(args.archive) as z:
        require(z.testzip() is None, 'ZIP integrity check failed')
        for seed in SEEDS:
            m, values = load_run(z, 'ses', seed)
            require(m['standard_patience'] == 30, 'Unexpected SES patience')
            dh.add(m['data_yaml_sha256']); ph.add(m['pretrained_sha256'])
            n = len(values); refs[seed] = n
            peak = max(values)
            for cid, (adaptive, delta_on, gate) in CONFIGS.items():
                stop, be, bf, reason = replay(values, adaptive, delta_on, gate)
                retained = max(values[:stop]) if stop is not None else None
                loss = round(peak-retained, 10) if retained is not None else None
                rows.append(dict(config=cid, seed=seed, adaptive=adaptive, min_delta=DELTA if delta_on else 0.0,
                    protection_gate=PROTECTION if gate else 0, schedule_anchor=PROTECTION if adaptive else '',
                    patience='30->12' if adaptive else '30', status=reason, stop_epoch=stop, available_SES_epochs=n,
                    SES_peak_fitness=peak, SES_peak_epoch=values.index(peak)+1,
                    best_recorded_fitness_at_stop=retained, fitness_loss_vs_SES=loss,
                    full_SES_peak_retained=(loss==0) if loss is not None else None,
                    meaningful_best_epoch=be, meaningful_best_fitness=bf,
                    epochs_saved_vs_SES=n-stop if stop is not None else None))
            # Validate 3 measured custom policies, including external Fixed-22 control.
            for key, cid, fixed in [('fes_delta','A4',30),('aes','A8',None),('fixed22_delta',None,22)]:
                am, av = load_run(z,key,seed)
                dh.add(am['data_yaml_sha256']); ph.add(am['pretrained_sha256'])
                require(am['min_delta']==DELTA and am['stopping_protection_epochs']==PROTECTION, f'Wrong custom settings: {key}')
                require(am['fixed_patience']==fixed, f'Wrong fixed patience: {key}')
                if key=='aes':
                    require(am['adaptive_initial_patience']==30 and am['adaptive_min_patience']==12,'Wrong adaptive settings')
                require(av==values[:len(av)], f'Shared trace mismatch: {key}, {seed}')
                if cid:
                    est=next(r['stop_epoch'] for r in rows if r['seed']==seed and r['config']==cid)
                else:
                    best, be=-math.inf,0; est=None
                    for e,v in enumerate(values,1):
                        if v>best+DELTA: best,be=v,e
                        if (e>=PROTECTION and e-be>=22) or e==MAX_EPOCHS: est=e; break
                require(est==len(av), f'Replay mismatch: {key}, {seed}: {est} vs {len(av)}')
                checks.append(f'{key} seed {seed}: replay = measured {est}; shared recorded trace matches.')
    require(len(dh)==len(ph)==1,'Dataset YAML or pretrained hash differs')
    baseline=statistics.mean(refs.values())
    summary=[]
    lookup={(r['config'],r['seed']):r for r in rows}
    for cid in CONFIGS:
        group=[lookup[cid,s] for s in SEEDS]
        complete=all(r['stop_epoch'] is not None for r in group)
        resolved=[r for r in group if r['stop_epoch'] is not None]
        stops=[r['stop_epoch'] for r in resolved]
        summary.append(dict(config=cid, adaptive=group[0]['adaptive'], min_delta=group[0]['min_delta'], protection_gate=group[0]['protection_gate'], patience=group[0]['patience'], resolved_seeds=len(resolved), total_seeds=len(SEEDS),
            **{f'stop_seed_{s}':lookup[cid,s]['stop_epoch'] for s in SEEDS},
            mean_epochs=statistics.mean(stops) if complete else None,
            sample_sd_epochs=statistics.stdev(stops) if complete else None,
            reduction_vs_mean_SES_pct=(baseline-statistics.mean(stops))/baseline*100 if complete else None,
            mean_best_recorded_fitness=statistics.mean(r['best_recorded_fitness_at_stop'] for r in resolved) if complete else None,
            mean_fitness_loss=statistics.mean(r['fitness_loss_vs_SES'] for r in resolved) if complete else None,
            seeds_retaining_full_SES_peak=sum(r['full_SES_peak_retained'] for r in resolved)))
    # Each contrast toggles exactly one component from off to on; positive epoch saving means earlier termination.
    contrasts=[]; contrast_summary=[]
    for idx, component in enumerate(('adaptive_patience','positive_delta','protection_gate')):
        for off, settings in CONFIGS.items():
            if settings[idx]: continue
            toggled=list(settings); toggled[idx]=True
            on=next(k for k,v in CONFIGS.items() if v==tuple(toggled))
            group=[]
            for seed in SEEDS:
                a,b=lookup[off,seed],lookup[on,seed]
                ok=a['stop_epoch'] is not None and b['stop_epoch'] is not None
                r=dict(component=component, off_config=off, on_config=on, seed=seed, off_stop_epoch=a['stop_epoch'], on_stop_epoch=b['stop_epoch'], epochs_saved_off_minus_on=a['stop_epoch']-b['stop_epoch'] if ok else None,
                    fitness_change_on_minus_off=round(b['best_recorded_fitness_at_stop']-a['best_recorded_fitness_at_stop'],10) if ok else None)
                contrasts.append(r); group.append(r)
            valid=[r for r in group if r['epochs_saved_off_minus_on'] is not None]
            contrast_summary.append(dict(component=component, off_config=off, on_config=on, resolved_pairs=len(valid), total_pairs=len(SEEDS), mean_epochs_saved=statistics.mean(r['epochs_saved_off_minus_on'] for r in valid) if len(valid)==len(SEEDS) else None, mean_fitness_change=statistics.mean(r['fitness_change_on_minus_off'] for r in valid) if len(valid)==len(SEEDS) else None))
    args.out.mkdir(parents=True,exist_ok=False)
    write_csv(args.out/'component_ablation_seedwise.csv',rows)
    write_csv(args.out/'component_ablation_summary.csv',summary)
    write_csv(args.out/'component_contrasts_seedwise.csv',contrasts)
    write_csv(args.out/'component_contrasts_summary.csv',contrast_summary)
    report=['Component-level factorial ablation — offline replay', 'Archive SHA-256: '+hashlib.sha256(args.archive.read_bytes()).hexdigest(),
        f'Seeds: {SEEDS}; SES measured epochs: {refs}; 24 factorial replay evaluations.',
        'Schedule anchor fixed at 50 regardless of protection gate. Gate disabled permits stopping from epoch 1.',
        'Strict improvement criterion fitness > best + delta for ALL custom policies, including zero-delta; A1 is not native SES.',
        'Nine measured custom stops checked (FES, AES, Fixed-22); Fixed-22 is external to the factorial design.', *checks,
        'Common dataset YAML and pretrained hashes; YAML hash does not establish image-level identity.',
        'Unresolved stops remain blank and no aggregate mean is reported for incomplete groups.',
        'Peak retention is relative to observed SES traces at saved precision, not a global optimum or evidence of identical checkpoints/test accuracy.',
        'No new training, timing, test evaluation or inference beyond observed traces.', '', 'Config | mean epochs | mean fitness loss | full peak retained']
    report += [f"{r['config']} | {r['mean_epochs']} | {r['mean_fitness_loss']} | {r['seeds_retaining_full_SES_peak']}/{len(SEEDS)}" for r in summary]
    report += ['', 'Component contrasts: off minus on epochs (positive = savings)']
    report += [f"{r['component']} {r['off_config']}->{r['on_config']}: {r['mean_epochs_saved']}" for r in contrast_summary]
    (args.out/'analysis_report.txt').write_text('\n'.join(report)+'\n',encoding='utf-8')
    print('\n'.join(report)); print(f'Outputs: {args.out.resolve()}')

if __name__ == '__main__':
    main()
