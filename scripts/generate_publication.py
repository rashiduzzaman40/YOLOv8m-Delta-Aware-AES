from pathlib import Path
import zipfile, json, io
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import argparse
P=argparse.ArgumentParser();P.add_argument('--evidence',type=Path,default=Path(__file__).resolve().parents[1]/'evidence'/'screened_dataset1_evidence.zip');P.add_argument('--out',type=Path,default=Path(__file__).resolve().parents[1]/'regenerated_publication');a=P.parse_args();out=a.out
for x in ['figures','tables','data']: (out/x).mkdir(parents=True,exist_ok=True)
methods=['SES','FES-Delta','AES','Fixed-22-Delta']; names=['SES','FES-Δ','AES','Fixed-22-Δ']; texnames=['SES','FES-$\\Delta$','AES','Fixed-22-$\\Delta$']; keys=['ses','fes_delta','aes','fixed22_delta']; seeds=[42,123,2026]; metrics=['precision','recall','map50','map5095','helmet_ap50','no_helmet_ap50']; cols=['epochs','training_hours']+metrics
z=zipfile.ZipFile(a.evidence);assert z.testzip() is None
master=pd.read_csv(z.open('master_results.csv')); assert len(master)==12 and not master.duplicated(['method','seed']).any()
logs={}; traces={}
for m,k in zip(methods,keys):
 for s in seeds:
  base=f'evidence/{k}_seed{s}/'; meta=json.load(z.open(base+'research_experiment_metadata.json'));r=master.query('method==@m and seed==@s').iloc[0]; assert meta['status']=='complete' and meta['stop_epoch']==r.epochs and np.isclose(meta['training_time_hours'],r.training_hours)
  for c in metrics: assert np.isclose(meta['clean_test'][c],r[c],rtol=0,atol=1e-15)
  logs[m,s]=pd.read_csv(z.open(base+'results.csv')); traces[m,s]=pd.read_csv(z.open(base+'stopping_trace.csv')); assert len(logs[m,s])==len(traces[m,s])==r.epochs
  assert np.allclose(logs[m,s]['metrics/mAP50-95(B)'],traces[m,s].fitness)
for s in seeds:
 for m in methods[1:]:
  l=logs[m,s].drop(columns='time'); assert np.allclose(l,logs['SES',s].iloc[:len(l)].drop(columns='time'),rtol=0,atol=0)
summary=master.groupby('method')[cols].agg(['mean','std']).loc[methods]; mean=lambda m,c:summary.loc[m,(c,'mean')]; sd=lambda m,c:summary.loc[m,(c,'std')]; red=lambda m,c,b='SES':100*(1-mean(m,c)/mean(b,c));
rows=[]
for m in methods:
 d={'method':m,'n':3};d.update({f'{c}_{stat}':summary.loc[m,(c,stat)] for c in cols for stat in ['mean','std']});d.update(epochs_reduction_vs_SES_pct=red(m,'epochs'),time_reduction_vs_SES_pct=red(m,'training_hours'));rows.append(d)
pd.DataFrame(rows).to_csv(out/'data/recalculated_summary.csv',index=False)
ss=[]
for delta in [0,.0001,.0003,.0005,.001]:
 row={'delta':delta}
 for s in seeds:
  best=-np.inf;be=0; stop=None
  for r in traces['SES',s].itertuples():
   e=r.epoch;f=r.fitness;p=30 if e<=50 else max(12,round(30-18*(e-50)/250))
   if f>best+delta:best=f;be=e
   if e>=50 and e-be>=p:stop=e;break
  assert stop is not None;row[f'seed_{s}']=stop
 vals=[row[f'seed_{s}'] for s in seeds];row.update(mean=np.mean(vals),sd=np.std(vals,ddof=1),reduction_vs_SES_pct=100*(1-np.mean(vals)/mean('SES','epochs')));ss.append(row)
sens=pd.DataFrame(ss);sens.to_csv(out/'data/delta_sensitivity.csv',index=False);assert sens.loc[3,[f'seed_{s}' for s in seeds]].tolist()==[int(master.query('method=="AES" and seed==@s').epochs.iloc[0]) for s in seeds]
master.to_csv(out/'data/master_results.csv',index=False)
# LaTeX tables: complete environments, double-column where necessary.
BS=chr(92); end=BS*2

def table(fname,caption,label,headers,body,wide=False,note=None):
 env='table*' if wide else 'table'; lines=[f'\\begin{{{env}}}[t]', '\\centering',f'\\caption{{{caption}}}',f'\\label{{{label}}}','\\small','\\setlength{\\tabcolsep}{3.5pt}',f'\\begin{{tabular}}{{l'+ 'r'*(len(headers)-1)+'}', '\\toprule',' & '.join(headers)+' '+end,'\\midrule']
 lines += [' & '.join(map(str,r))+' '+end for r in body];lines += ['\\bottomrule','\\end{tabular}'];
 if note:lines += ['\\par\\smallskip','{\\footnotesize '+note+'\\par}']
 lines += [f'\\end{{{env}}}','']; (out/'tables'/fname).write_text('\n'.join(lines),encoding='utf-8')
fmt=lambda m,c,n: f'${mean(m,c):.{n}f} \\pm {sd(m,c):.{n}f}$'
# dataset totals from supplied screened counts; not derived from images in ZIP.
table('dataset_distribution.tex','Image and annotation counts for Screened Dataset 1.','tab:dataset_distribution',['Partition','Images','Helmet','No Helmet','Total objects'],[['Train','14,140','11,912','11,913','23,825'],['Validation','1,823','1,604','1,560','3,164'],['Test','1,527','1,348','1,297','2,645'],['Total','17,490','14,864','14,770','29,634']],wide=True)
table('overall_detection_results.tex','Screened test detection performance (mean $\\pm$ sample SD over three seeds).','tab:overall_detection_results',['Method','Precision','Recall','mAP$_{50}$','mAP$_{50:95}$','Helmet AP$_{50}$','No Helmet AP$_{50}$'],[[tn]+[fmt(m,c,4) for c in metrics] for m,tn in zip(methods,texnames)],True)
table('training_efficiency_results.tex','Training efficiency on Screened Dataset 1 (mean $\\pm$ sample SD). Reductions use the ratio of method means relative to SES.','tab:training_efficiency_results',['Method','Epochs','Time (h)','Budget saved (\\%)','Epoch reduction (\\%)','Time reduction (\\%)'],[[tn,fmt(m,'epochs',2),fmt(m,'training_hours',2),f'${100*(1-mean(m,"epochs")/300):.2f} \\pm {100*sd(m,"epochs")/300:.2f}$',f'{red(m,"epochs"):.2f}',f'{red(m,"training_hours"):.2f}'] for m,tn in zip(methods,texnames)],True)
body=[]
for s in seeds:
 for m,tn in zip(methods,texnames):
  r=master.query('method==@m and seed==@s').iloc[0];body.append([tn,s,int(r.epochs),f'{r.training_hours:.2f}']+[f'{r[c]:.4f}' for c in metrics[:4]])
table('seedwise_results.tex','Seed-wise training efficiency and screened test performance for the four stopping configurations.','tab:seedwise_results',['Method','Seed','Epochs','Time (h)','Precision','Recall','mAP$_{50}$','mAP$_{50:95}$'],body,True)
table('fixed22_seedwise.tex','Seed-wise results of the Fixed-22-$\\Delta$ ablation.','tab:fixed22_seedwise',['Seed','Epochs','Time (h)','Precision','Recall','mAP$_{50}$','mAP$_{50:95}$'],[r[1:] for r in body if r[0]==texnames[3]],True)
table('delta_sensitivity.tex','Offline replay of the adaptive patience schedule at alternative minimum improvement thresholds, using screened SES validation traces.','tab:delta_sensitivity',['$\\Delta$','Seed 42','Seed 123','Seed 2026','Mean $\\pm$ SD','Reduction (\\%)'],[[f'{r.delta:.4f}',int(r.seed_42),int(r.seed_123),int(r.seed_2026),f'${r.mean:.2f} \\pm {r.sd:.2f}$',f'{r.reduction_vs_SES_pct:.2f}'] for r in sens.itertuples()],True,note='Reduction relative to measured SES mean. Alternative thresholds are replay estimates from rounded fitness, not independent training runs. The selected threshold 0.0005 reproduces the measured AES stopping epochs.')
table('ablation_aggregate.tex','Aggregate comparison of AES and Fixed-22-$\\Delta$ on Screened Dataset 1.','tab:ablation_aggregate',['Method','Epochs','Time (h)','Budget saved (\\%)','mAP$_{50}$','mAP$_{50:95}$'],[[texnames[i],fmt(methods[i],'epochs',2),fmt(methods[i],'training_hours',2),f'${100*(1-mean(methods[i],"epochs")/300):.2f} \\pm {100*sd(methods[i],"epochs")/300:.2f}$',fmt(methods[i],'map50',4),fmt(methods[i],'map5095',4)] for i in [2,3]],True)
# plots
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':10,'axes.titlesize':10,'legend.fontsize':8,'xtick.labelsize':9,'ytick.labelsize':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none','savefig.dpi':600,'axes.grid':False})
colors=['#526477','#0072B2','#009E73','#D55E00'];markers=['o','s','^','D'];
def save(fig,n):
 for ext in ['pdf','png','svg']:fig.savefig(out/'figures'/f'{n}.{ext}',bbox_inches='tight',pad_inches=.06,facecolor='white')
 plt.close(fig)
fig,ax=plt.subplots(figsize=(7.1,3.45),layout='constrained'); x=np.arange(3)
for m,n,c,mk in zip(methods,names,colors,markers):
 v=[int(master.query('method==@m and seed==@s').epochs.iloc[0]) for s in seeds];ax.plot(x,v,marker=mk,ms=6,lw=1.5,color=c,label=n)
ax.set_xticks(x,seeds);ax.set_xlabel('Random seed');ax.set_ylabel('Stopping epoch');ax.set_ylim(95,185);ax.grid(axis='y',alpha=.25);ax.legend(ncol=4,loc='upper left',frameon=False);save(fig,'figure3_stopping_epoch_comparison')
fig,axs=plt.subplots(1,2,figsize=(7.1,3.35),layout='constrained');x=np.arange(4)
for ax,col,ylabel in zip(axs,['epochs','training_hours'],['Stopping epoch','Training time (h)']):
 for i,(m,c,mk) in enumerate(zip(methods,colors,markers)):
  ax.errorbar(i,mean(m,col),yerr=sd(m,col),fmt=mk,color=c,capsize=4,ms=7,lw=1.5,zorder=3)
  vals=master[master.method==m][col].to_numpy();ax.scatter(i+np.array([-.11,0,.11]),vals,s=15,color=c,alpha=.45,zorder=2)
 ax.set_xticks(x,names,rotation=15,ha='right');ax.set_ylabel(ylabel);ax.grid(axis='y',alpha=.22);ax.set_ylim(bottom=0)
axs[0].set_title('(a) Executed epochs');axs[1].set_title('(b) Wall-clock time');save(fig,'training_efficiency')
fig,axs=plt.subplots(3,1,figsize=(7.1,6.5),sharex=True,layout='constrained');
for ax,s in zip(axs,seeds):
 t=traces['SES',s];ax.plot(t.epoch,t.fitness,color='#354052',lw=1.2);best=t.loc[t.fitness.idxmax()];ax.scatter(best.epoch,best.fitness,facecolor='white',edgecolor='black',s=35,zorder=5)
 for m,c,mk in zip(methods,colors,markers):
  e=int(master.query('method==@m and seed==@s').epochs.iloc[0]);f=t.loc[t.epoch==e,'fitness'].iloc[0];ax.axvline(e,color=c,ls='--',lw=.9,alpha=.8);ax.scatter(e,f,marker=mk,facecolor=c if m!='Fixed-22-Delta' else 'none',edgecolor=c,s=35,zorder=5)
 ax.set_title(f'Seed {s}',loc='left');ax.set_ylabel('Validation mAP$_{50:95}$');ax.grid(axis='y',alpha=.2);ax.set_xlim(0,183)
axs[-1].set_xlabel('Epoch'); handles=[Line2D([0],[0],color='#354052',label='Shared fitness trace'),Line2D([0],[0],marker='o',mfc='white',mec='black',ls='none',label='Raw peak')]+[Line2D([0],[0],color=c,marker=mk,ls='--',label=n) for n,c,mk in zip(names,colors,markers)];axs[0].legend(handles=handles,ncol=3,frameon=False,loc='lower right');save(fig,'aes_validation_metrics')
fig,ax=plt.subplots(figsize=(7.1,3.65),layout='constrained');x=np.arange(len(sens));
for s,mk,c in zip(seeds,['o','s','^'],['#526477','#0072B2','#D55E00']):ax.plot(x,sens[f'seed_{s}'],marker=mk,ms=4,lw=1,alpha=.8,color=c,label=f'Seed {s}')
ax.errorbar(x,sens['mean'],yerr=sens['sd'],fmt='D-',color='black',capsize=4,lw=1.6,ms=5,label='Mean ± sample SD');ax.axhline(mean('SES','epochs'),color='#777777',ls=':',label='Measured SES mean');ax.scatter(3,sens.loc[3,'mean'],s=140,facecolors='none',edgecolors='#009E73',linewidths=1.5,zorder=5,label='Measured AES setting');ax.set_xticks(x,[f'{d:.4f}' for d in sens.delta]);ax.set_xlabel('Minimum meaningful improvement (Δ)');ax.set_ylabel('Stopping epoch');ax.set_ylim(95,185);ax.grid(axis='y',alpha=.22);ax.legend(ncol=2,loc='upper right',frameon=False,fontsize=8);save(fig,'delta_sensitivity')
# Counts-only figure (not bounding-box locations/sizes)
fig,ax=plt.subplots(figsize=(7.1,3.1),layout='constrained');x=np.arange(3);w=.34
for i,(n,v,c) in enumerate([('Helmet',[11912,1604,1348],colors[1]),('No Helmet',[11913,1560,1297],colors[3])]):
 bars=ax.bar(x+(i-.5)*w,v,w,label=n,color=c);ax.bar_label(bars,labels=[f'{n:,}' for n in v],padding=3,fontsize=8)
ax.set_xticks(x,['Train','Validation','Test']);ax.set_ylabel('Object annotations');ax.set_ylim(0,14000);ax.legend(frameon=False);ax.grid(axis='y',alpha=.2);save(fig,'screened_class_distribution')
print('Recalculated 12 runs; all shared logged numeric trajectories match, excluding time. All five figures and seven tables generated.')
