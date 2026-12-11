"""Offline replay of the original SES trajectories; no model training."""
import argparse
import csv
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEEDS = (42, 123, 2026)
DELTAS = (0.0001, 0.0003, 0.0005, 0.0010)
FITNESS = 'metrics/mAP50-95(B)'


def load_rows(path):
    with path.open(newline='', encoding='utf-8-sig') as stream:
        rows = [{k.strip(): v.strip() for k, v in row.items()}
                for row in csv.DictReader(stream)]
    if not rows or [int(r['epoch']) for r in rows] != list(range(1, len(rows)+1)):
        raise ValueError(f'Expected consecutive one-based epochs: {path}')
    return rows


def replay(rows, delta):
    best, best_epoch = -math.inf, 0
    for row in rows:
        epoch, fitness = int(row['epoch']), float(row[FITNESS])
        if not math.isfinite(fitness):
            raise ValueError(f'Nonfinite fitness at epoch {epoch}')
        if fitness > best + delta:
            best, best_epoch = fitness, epoch
        patience = 30 if epoch <= 50 else max(12, round(30 - (epoch-50)/250*18))
        if epoch >= 50 and epoch-best_epoch >= patience:
            return epoch
    if len(rows) == 300:
        return 300
    raise ValueError('Stopping condition not reached within recorded trajectory; replay is censored.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plot', action='store_true', help='Also render PNG and SVG (requires matplotlib).')
    args = parser.parse_args()
    ses = {s: load_rows(ROOT/'input_logs'/'SES'/f'results_seed{s}.csv') for s in SEEDS}
    aes = {s: load_rows(ROOT/'input_logs'/'AES'/f'adaptive_es_log_seed{s}.csv') for s in SEEDS}
    baseline = [len(ses[s]) for s in SEEDS]
    baseline_mean = statistics.mean(baseline)
    actual_aes = [len(aes[s]) for s in SEEDS]
    for s in SEEDS:
        if not all(math.isclose(float(a['fitness']), float(b[FITNESS]), rel_tol=0, abs_tol=1e-5) for a,b in zip(aes[s],ses[s])) or len(aes[s]) > len(ses[s]):
            raise ValueError(f'AES/SES trajectory mismatch for seed {s}')
        if aes[s][-1]['stop_requested'].lower() != 'true':
            raise ValueError(f'Missing final AES stop flag for seed {s}')
    records = []
    for delta in (None, *DELTAS):
        stops = baseline if delta is None else [replay(ses[s],delta) for s in SEEDS]
        if delta == 0.0005 and stops != actual_aes:
            raise ValueError('Replay does not reproduce original AES stop epochs')
        mean, sd = statistics.mean(stops), statistics.stdev(stops)
        records.append({'configuration':'SES (actual)' if delta is None else 'AES (offline replay)',
                        'minimum_delta':'' if delta is None else f'{delta:.4f}',
                        **{f'seed_{s}':v for s,v in zip(SEEDS,stops)},
                        'mean_stop_epoch':f'{mean:.1f}', 'sample_sd':f'{sd:.1f}',
                        'reduction_vs_SES_percent':f'{100*(baseline_mean-mean)/baseline_mean:.2f}'})
    out = ROOT/'delta_sensitivity_results.csv'
    with out.open('w',newline='',encoding='utf-8') as stream:
        w = csv.DictWriter(stream,fieldnames=list(records[0])); w.writeheader(); w.writerows(records)
    print(out.read_text())
    print('Verified replay at delta=0.0005:',actual_aes)
    if args.plot:
        import matplotlib.pyplot as plt
        means = [statistics.mean([replay(ses[s],d) for s in SEEDS]) for d in DELTAS]
        sds = [statistics.stdev([replay(ses[s],d) for s in SEEDS]) for d in DELTAS]
        fig, ax = plt.subplots(figsize=(7,4.6),layout='constrained')
        ax.axhline(baseline_mean,linestyle='--',label='SES (actual mean)')
        ax.errorbar(DELTAS,means,yerr=sds,fmt='o-',capsize=4,label='AES replay (mean ± SD)')
        ax.scatter([0.0005],[statistics.mean(actual_aes)],marker='D',s=45,label='Original AES (actual mean)',zorder=4)
        for d,m in zip(DELTAS,means):
            ax.annotate(f'{m:.1f}',(d,m),xytext=(0,-14),textcoords='offset points',ha='center')
        ax.set(xlabel='Minimum-delta threshold',ylabel='Stopping epoch',xticks=DELTAS)
        ax.set_xticklabels([f'{d:.4f}' for d in DELTAS]); ax.legend(); ax.grid(alpha=.2)
        for ext in ('png','svg'):
            fig.savefig(ROOT/f'delta_sensitivity_reproduced.{ext}',dpi=300)
        plt.close(fig)


if __name__ == '__main__':
    main()
