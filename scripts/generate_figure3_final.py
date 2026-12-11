from pathlib import Path
import zipfile
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator, FormatStrFormatter
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
ARCHIVE=ROOT/'evidence'/'screened_dataset1_evidence.zip'
OUT=ROOT/'regenerated_figures'/'aes_validation_metrics_final'
OUT.parent.mkdir(parents=True, exist_ok=True)
METRIC='metrics/mAP50-95(B)'
SEEDS=[42,123,2026]
METHODS=[('ses','SES','#46566A','o'),('fes_delta','FES-Δ','#0072B2','s'),('aes','AES','#00866C','^'),('fixed22_delta','Fixed-22-Δ','#B9510C','D')]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,'axes.linewidth':0.65,'pdf.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white','figure.facecolor':'white','text.color':'#192533','axes.labelcolor':'#192533','xtick.color':'#192533','ytick.color':'#192533'})
with zipfile.ZipFile(ARCHIVE) as z:
    runs={}
    for seed in SEEDS:
        for method, *_ in METHODS:
            d=pd.read_csv(z.open(f'evidence/{method}_seed{seed}/results.csv'))
            d.columns=d.columns.str.strip()
            assert np.array_equal(d.epoch.to_numpy(),np.arange(1,len(d)+1))
            runs[seed,method]=d
    for seed in SEEDS:
        a=runs[seed,'ses']
        for method,*_ in METHODS:
            b=runs[seed,method]
            assert np.array_equal(a[METRIC].iloc[:len(b)].to_numpy(),b[METRIC].to_numpy())

fig=plt.figure(figsize=(7.15,6.65))
outer=fig.add_gridspec(3,1,left=.166,right=.978,bottom=.069,top=.895,hspace=.29)
legend=[Line2D([0],[0],color='#263747',lw=1.3,label='Shared validation trace'),Line2D([0],[0],marker='o',mfc='white',mec='#162330',mew=1.05,ms=5,linestyle='None',label='First recorded fitness peak')]
for _,name,color,marker in METHODS:
    legend.append(Line2D([0],[0],marker=marker,color=color,mfc=color,mec=color,ms=4.8,linestyle='None',label=name))
fig.legend(handles=legend,loc='upper center',bbox_to_anchor=(.52,.987),ncol=3,frameon=False,fontsize=8,handlelength=1.8,columnspacing=1.5,handletextpad=.5,labelspacing=.55)
for i,seed in enumerate(SEEDS):
    g=outer[i].subgridspec(2,1,height_ratios=[1.6,1.0],hspace=.065)
    ax=fig.add_subplot(g[0]); strip=fig.add_subplot(g[1],sharex=ax)
    a=runs[seed,'ses']; e=a.epoch.to_numpy(); v=a[METRIC].to_numpy(); peak=int(e[np.argmax(v)])
    ax.plot(e,v,lw=1.28,color='#263747',solid_capstyle='round',zorder=3)
    ax.scatter([peak],[v[peak-1]],s=26,facecolor='white',edgecolor='#162330',linewidth=1.05,zorder=5)
    ax.annotate(f'Peak: {peak}',(peak,v[peak-1]),xytext=(0,-10),textcoords='offset points',ha='center',va='top',fontsize=7.3,color='#263747',zorder=6)
    ax.set_title(f'({chr(97+i)}) Seed {seed}',loc='left',fontweight='semibold',fontsize=9.2,pad=3)
    ax.set_xlim(0,190); ax.set_ylim(.235,.575); ax.set_yticks([.25,.35,.45,.55]); ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.grid(axis='y',color='#E2E7EB',lw=.55); ax.set_axisbelow(True)
    ax.set_ylabel('Validation\nmAP@0.5:0.95',fontsize=8.2,labelpad=5)
    for side in ['top','right']:ax.spines[side].set_visible(False)
    ax.tick_params(axis='x',bottom=False,labelbottom=False)
    ax.tick_params(axis='y',length=2.6,pad=3)
    # Separate method rows retain exact x coordinates even for coincident stops.
    strip.set_facecolor('#F5F7F9')
    strip.set_ylim(-.48,3.48); strip.set_yticks([3,2,1,0]); strip.set_yticklabels([m[1] for m in METHODS],fontsize=7.4)
    for y, (method,name,color,marker) in zip([3,2,1,0],METHODS):
        stop=int(runs[seed,method].epoch.iloc[-1]);
        strip.axhline(y,color='#E1E6EA',lw=.42,zorder=0)
        strip.scatter([stop],[y],s=22,marker=marker,facecolor=color,edgecolor=color,linewidth=.6,zorder=4)
        strip.annotate(str(stop),(stop,y),xytext=(5,0),textcoords='offset points',ha='left',va='center',color=color,fontsize=7.7,fontweight='medium')
        if method=='ses': assert stop==len(a)
        # vertical guides in upper panel, unique positions only
    for stop in sorted({len(runs[seed,m[0]]) for m in METHODS}):
        ax.axvline(stop,color='#9CA9B4',ls=(0,(2,2)),lw=.65,zorder=1)
    for tick, (_,_,c,_) in zip(strip.get_yticklabels(),METHODS):tick.set_color(c)
    strip.tick_params(axis='y',length=0,pad=5)
    strip.set_xticks(np.arange(0,176,25))
    strip.tick_params(axis='x',labelbottom=(i==2),bottom=(i==2),length=2.5,pad=3)
    for side in ['top','right','left']:strip.spines[side].set_visible(False)
    strip.spines['bottom'].set_color('#BAC5CF')
    if i==2:strip.set_xlabel('Training epoch',labelpad=4)
for fmt in ['pdf','png','svg']:
    fig.savefig(OUT.with_suffix('.'+fmt),dpi=600 if fmt=='png' else None)
print('Created',OUT)
