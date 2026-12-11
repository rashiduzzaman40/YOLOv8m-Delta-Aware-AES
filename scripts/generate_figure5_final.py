"""Reconstructed grouped dot-plot generator; values read from actual saved logs."""
from pathlib import Path
import zipfile
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
ROOT=Path(__file__).resolve().parents[1]
SEEDS=[42,123,2026]
METHODS=[('ses','SES','#46566A','o'),('fes_delta','FES-Δ','#0072B2','s'),('aes','AES','#00866C','^'),('fixed22_delta','Fixed-22-Δ','#B9510C','D')]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'svg.fonttype':'none','text.color':'#192533','axes.labelcolor':'#192533','xtick.color':'#192533','ytick.color':'#192533'})
fig,ax=plt.subplots(figsize=(7.15,3.5));fig.subplots_adjust(left=.10,right=.98,bottom=.17,top=.84)
with zipfile.ZipFile(ROOT/'evidence/screened_dataset1_evidence.zip') as z:
    for i,seed in enumerate(SEEDS):
        if i%2==0: ax.axvspan(i-.43,i+.43,color='#F0F3F5',zorder=0)
        for j,(key,name,color,marker) in enumerate(METHODS):
            d=pd.read_csv(z.open(f'evidence/{key}_seed{seed}/results.csv'));e=int(d.epoch.iloc[-1]);assert len(d)==e
            x=i+(-.30+j*.20);ax.scatter(x,e,c=color,marker=marker,s=43,edgecolors='white',linewidths=.5,zorder=3)
            ax.annotate(str(e),(x,e),xytext=(0,6),textcoords='offset points',ha='center',color=color,fontweight='bold',fontsize=9)
ax.set(xlim=(-.52,2.52),ylim=(98,185),xticks=range(3),xticklabels=SEEDS,yticks=[100,120,140,160,180],xlabel='Random seed',ylabel='Stopping epoch');ax.grid(axis='y',color='#DCE3E9',lw=.6);ax.set_axisbelow(True)
for k in ['top','right']:ax.spines[k].set_visible(False)
fig.legend(handles=[Line2D([],[],marker=m,color=c,linestyle='none',label=n,markersize=7) for _,n,c,m in METHODS],loc='upper center',ncol=4,frameon=False,bbox_to_anchor=(.52,.98))
OUT = ROOT / 'regenerated_figures'
OUT.mkdir(parents=True, exist_ok=True)
for ext in ['pdf', 'png', 'svg']:
    fig.savefig(OUT / f'stopping_epoch_comparison_regenerated.{ext}', dpi=600)
