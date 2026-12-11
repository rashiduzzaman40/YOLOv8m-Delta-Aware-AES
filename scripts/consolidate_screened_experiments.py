"""Consolidate the 12 screened Dataset 1 runs. Read-only for source folders.
Requires PyYAML (python -m pip install pyyaml). Run with --help for options.
"""
import argparse, csv, hashlib, json, math, statistics, zipfile
from pathlib import Path, PureWindowsPath
import yaml

METHODS = {'ses':'SES', 'fes_delta':'FES-Delta', 'aes':'AES', 'fixed22_delta':'Fixed-22-Delta'}
SEEDS = (42,123,2026)
METRICS = ('precision','recall','map50','map5095','helmet_ap50','no_helmet_ap50')
COMMON = dict(epochs=300, batch=16, imgsz=640, optimizer='AdamW', lr0=.001, lrf=.01,
              momentum=.937, weight_decay=.0005, warmup_epochs=3, cos_lr=False,
              mosaic=1., mixup=0., copy_paste=0., close_mosaic=10, deterministic=True,
              amp=True, workers=0, pretrained=True, resume=False, val=True, save=True, device='0')
HASH_FIELDS = ('data_yaml_sha256','pretrained_sha256')
FILES = ('research_experiment_metadata.json','args.yaml','results.csv','stopping_trace.csv')

def read_csv(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return [{k.strip():v.strip() for k,v in row.items()} for row in csv.DictReader(f)]

def write_csv(p, rows, fields):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); w.writeheader(); w.writerows(rows)

def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def flag(v):
    if str(v).lower() not in ('true','false','1','0'): raise ValueError(f'Invalid boolean {v}')
    return str(v).lower() in ('true','1')

def check_run(folder,m,key,seed):
    errors=[]; warnings=[]; row={'method':METHODS[key],'seed':seed,'folder':str(folder)}
    def require(ok,msg):
        if not ok: errors.append(msg)
    def warn(ok,msg):
        if not ok: warnings.append(msg)
    for fn in FILES: require((folder/fn).is_file(),f'Missing {fn}')
    if errors: return row,errors,warnings
    a=yaml.safe_load((folder/'args.yaml').read_text(encoding='utf-8-sig'))
    r=read_csv(folder/'results.csv'); t=read_csv(folder/'stopping_trace.csv')
    require(m['status']=='complete','Metadata status not complete')
    require(a['seed']==seed,'args seed differs from metadata')
    require(a['model']=='yolov8m.pt' and m['model']=='yolov8m.pt','Model mismatch')
    require(a['data']==m['data'],'Data path mismatch')
    require('dataset_1_screened' in m['data'].lower(),'Not a screened Dataset 1 path')
    for k,v in COMMON.items():
        actual=a.get(k)
        require(str(actual)==str(v) if k=='device' else actual==v,f'args {k}: expected {v}, got {actual}')
    for k,v in m['training_arguments'].items():
        if k in a: require(str(a[k])==str(v) if k=='device' else a[k]==v,f'args vs metadata mismatch: {k}')
    require(a['patience']==(30 if key=='ses' else 0),'Incorrect native patience setting')
    require(m['max_epochs']==300,'Metadata maximum epochs mismatch')
    if key=='ses': require(m['standard_patience']==30,'SES patience mismatch')
    else:
        require(m['min_delta']==.0005 and m['stopping_protection_epochs']==50,'Custom delta/protection mismatch')
        if key=='aes': require(m['adaptive_initial_patience']==30 and m['adaptive_min_patience']==12,'AES schedule endpoints mismatch')
        else: require(m['fixed_patience']==(30 if key=='fes_delta' else 22),'Fixed patience mismatch')
    n=int(m['epochs_completed']); require(1<=n<=300 and n==int(m['stop_epoch']),'Epoch metadata mismatch')
    for name,log in [('results',r),('trace',t)]:
        require([int(x['epoch']) for x in log]==list(range(1,n+1)),f'{name}: missing/duplicate/out-of-order epochs')
    row.update(epochs=n,training_hours=float(m['training_time_hours']),validation_best_map5095=max(float(x['metrics/mAP50-95(B)']) for x in r),csv_elapsed_hours=float(r[-1]['time'])/3600)
    require(math.isfinite(row['training_hours']) and row['training_hours']>0,'Invalid training time')
    warn(abs(row['training_hours']-row['csv_elapsed_hours'])<=.1,'Metadata and CSV elapsed time differ by >6 minutes')
    for k in METRICS:
        row[k]=float(m['clean_test'][k]); require(math.isfinite(row[k]) and 0<=row[k]<=1,f'Invalid test metric: {k}')
    require(abs(row['map50']-(row['helmet_ap50']+row['no_helmet_ap50'])/2)<1e-6,'Class AP mean differs from test mAP50')
    for k in HASH_FIELDS:
        row[k]=m.get(k,''); require(len(row[k])==64 and all(c in '0123456789abcdef' for c in row[k].lower()),f'Missing/invalid {k}')
    for k in ('ultralytics','torch','cuda','gpu','python','platform'): row[k]=m.get(k,''); require(bool(row[k]),f'Missing {k}')
    # Replay the logged stopping rule, allowing for fitness rounding to 5 decimals.
    best=-math.inf; be=0; first_stop=None; ambiguity=0
    for x,y in zip(t,r):
        e=int(x['epoch']); f=float(x['fitness']); improved=flag(x['improvement'])
        require(math.isfinite(f) and 0<=f<=1,f'Epoch {e}: invalid fitness')
        require(abs(f-float(y['metrics/mAP50-95(B)']))<=1e-5 and abs(f-float(x['mAP50_95']))<=1e-5,f'Epoch {e}: fitness mismatch')
        require(abs(float(x['mAP50'])-float(y['metrics/mAP50(B)']))<=1e-5,f'Epoch {e}: mAP50 mismatch')
        delta=0 if key=='ses' else .0005
        expected=(f>=best if key=='ses' else f>best+delta)
        if expected!=improved:
            if abs(f-best-delta)<=1.00001e-5: ambiguity+=1
            else: require(False,f'Epoch {e}: improvement decision mismatch')
        # Use recorded decision when rounding obscures the original full-precision value.
        if improved: best,be=f,e
        p=30 if key in ('ses','fes_delta') else 22 if key=='fixed22_delta' else max(12,round(30-18*max(0,e-50)/250))
        require(int(x['patience'])==p,f'Epoch {e}: patience mismatch')
        require(int(x['best_epoch'])==be and abs(float(x['best_fitness'])-best)<=1e-5,f'Epoch {e}: best tracking mismatch')
        require(int(x['epochs_without_improvement'])==e-be,f'Epoch {e}: counter mismatch')
        decision=(e>=50 and e-be>=p) if key!='ses' else e-be>=p
        if key=='ses':
            require(not flag(x['custom_stop_requested']),f'Epoch {e}: unexpected custom stop')
            if e<300: require(flag(x['trainer_stop_before_callback'])==decision,f'Epoch {e}: native stop mismatch')
        else:
            require(flag(x['custom_stop_requested'])==decision,f'Epoch {e}: custom stop mismatch')
            if e<300: require(not flag(x['trainer_stop_before_callback']),f'Epoch {e}: unexpected native stop')
        if (decision or e==300) and first_stop is None: first_stop=e
    require(first_stop==n,f'First stopping epoch {first_stop} differs from recorded {n}')
    if key!='ses':
        require(m['meaningful_best_epoch']==be and abs(m['best_meaningful_fitness']-best)<=1e-5,'Meaningful best metadata mismatch')
        if n<300: require(m['custom_stop_requested_epoch']==n,'Custom stop metadata mismatch')
    if ambiguity: warnings.append(f'{ambiguity} near-boundary decision(s) need full-precision fitness for independent replay')
    row['meaningful_or_native_best_epoch']=be
    for name in ('best','last'):
        w=folder/'weights'/f'{name}.pt'; row[f'{name}_weights_present']=w.is_file() and w.stat().st_size>0
        warn(row[f'{name}_weights_present'],f'{name}.pt absent or empty (weights not evaluated)')
    # Check actual referenced YAML and initial checkpoint if available on this machine.
    for path_key,hash_key in [('data','data_yaml_sha256'),('pretrained_checkpoint','pretrained_sha256')]:
        pth=Path(m[path_key]); available=pth.is_file()
        if available: require(sha(pth)==m[hash_key],f'Current {path_key} hash differs from recorded hash')
        else: warnings.append(f'Original {path_key} file not accessible for hash check')
    return row,errors,warnings

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(r'D:\Research_Program\runs\screened_dataset1_yolov8m\train'))
    parser.add_argument('--out',type=Path,default=Path(r'D:\Research_Program\screened_dataset1_consolidated'))
    args=parser.parse_args(); root=args.root.resolve(); out=args.out.resolve()
    if not root.is_dir(): parser.error(f'Run root does not exist: {root}')
    if out==root or root in out.parents: parser.error('Choose an output directory outside the run root')
    out.mkdir(parents=True,exist_ok=True)
    found={}; issues=[]; rows=[]; evidence=[]
    for p in sorted(root.rglob('research_experiment_metadata.json')):
        try:
            m=json.loads(p.read_text(encoding='utf-8-sig')); k=(m['method_key'].lower(),int(m['seed']))
            if k[0] not in METHODS or k[1] not in SEEDS: continue
            if 'dataset_1_screened' not in m['data'].lower(): continue
            found.setdefault(k,[]).append((p.parent,m))
        except Exception as exc: issues.append(f'ERROR unreadable metadata {p}: {exc}')
    for key in METHODS:
        for seed in SEEDS:
            label=f'{METHODS[key]} seed {seed}'; matches=found.get((key,seed),[])
            if len(matches)!=1:
                issues.append(f'ERROR {label}: {len(matches)} matching metadata records (expected exactly one)'); continue
            folder,m=matches[0]; evidence.append((key,seed,folder))
            try: row,err,wrn=check_run(folder,m,key,seed)
            except Exception as exc: row={'method':METHODS[key],'seed':seed,'folder':str(folder)};err=[str(exc)];wrn=[]
            row['status']='FAIL' if err else 'PASS_WITH_WARNINGS' if wrn else 'PASS'; rows.append(row)
            issues.extend(f'ERROR {label}: {x}' for x in err); issues.extend(f'WARNING {label}: {x}' for x in wrn)
            print(label,row['status'])
    fields=['method','seed','status','epochs','meaningful_or_native_best_epoch','training_hours','csv_elapsed_hours','validation_best_map5095',*METRICS,'best_weights_present','last_weights_present',*HASH_FIELDS,'ultralytics','torch','cuda','gpu','python','platform','folder']
    write_csv(out/'master_results.csv',rows,fields)
    for field in (*HASH_FIELDS,'ultralytics','torch','cuda','gpu','python','platform'):
        vals={r.get(field) for r in rows if r.get(field)}
        if len(vals)>1: issues.append(f'ERROR Cross-run mismatch: {field}: {sorted(vals)}')
    complete=len(rows)==12 and not any(i.startswith('ERROR') for i in issues)
    summary=[]; paired=[]
    if complete:
        base=[r for r in rows if r['method']=='SES']
        for key,name in METHODS.items():
            group=[r for r in rows if r['method']==name]; item={'method':name,'n':len(group)}
            for field in ('epochs','training_hours',*METRICS):
                vals=[r[field] for r in group];item[field+'_mean']=statistics.mean(vals);item[field+'_sd']=statistics.stdev(vals)
            for field in ('epochs','training_hours'):
                item[field+'_reduction_vs_SES_pct']=100*(1-item[field+'_mean']/statistics.mean(r[field] for r in base))
            summary.append(item)
        for name in ('FES-Delta','SES','Fixed-22-Delta'):
            for seed in SEEDS:
                a=next(r for r in rows if r['method']=='AES' and r['seed']==seed); b=next(r for r in rows if r['method']==name and r['seed']==seed)
                paired.append(dict(comparator=name,seed=seed,**{f'AES_minus_{k}':a[k]-b[k] for k in ('epochs','training_hours',*METRICS)}))
    summary_fields=['method','n',*[f'{k}_{s}' for k in ('epochs','training_hours',*METRICS) for s in ('mean','sd')],'epochs_reduction_vs_SES_pct','training_hours_reduction_vs_SES_pct']
    write_csv(out/'method_summary.csv',summary,summary_fields)
    write_csv(out/'paired_AES_comparison.csv',paired,['comparator','seed',*[f'AES_minus_{k}' for k in ('epochs','training_hours',*METRICS)]])
    report=f'Records found: {len(rows)}/12\nOverall: '+('PASS (with warnings)' if complete and issues else 'PASS' if complete else 'INCOMPLETE / FAIL')+'\n'+ '\n'.join(issues)+'\n\nChecks are limited to saved logs, metadata, configuration and accessible file hashes. No weights are evaluated; YAML hash alone does not establish image-level integrity. Summary and paired tables are withheld on errors.\n'
    (out/'verification_report.txt').write_text(report,encoding='utf-8')
    z=out/'screened_dataset1_evidence.zip'
    with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as archive:
        for f in ('master_results.csv','method_summary.csv','paired_AES_comparison.csv','verification_report.txt'): archive.write(out/f,f)
        for key,seed,folder in evidence:
            for fn in FILES:
                p=folder/fn
                if p.is_file(): archive.write(p,f'evidence/{key}_seed{seed}/{fn}')
    print(report); print(f'Upload this ZIP: {z}')
    return 0 if complete else 1

if __name__=='__main__': raise SystemExit(main())
