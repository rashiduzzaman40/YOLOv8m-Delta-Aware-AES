from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator

ROOT=Path(__file__).resolve().parents[1]
ARCHIVE=ROOT/'evidence'/'screened_dataset1_evidence.zip'
OUT=ROOT/'regenerated_figures'/'delta_sensitivity_final'
OUT.parent.mkdir(parents=True, exist_ok=True)
SEEDS=[42,123,2026]
DELTAS=[0,0.0001,0.0003,0.0005,0.0010]

def replay(trace, delta):
    best=-float('inf'); best_epoch=0
    for e, fitness in zip(trace.epoch,trace.fitness):
        e=int(e)
        if fitness>best+delta:
            best=fitness; best_epoch=e
        p=30 if e<=50 else max(12,round(30-(e-50)/250*18))
        if e>=50 and e-best_epoch>=p:
            return e
        if e==300:
            return e
    raise ValueError('Replay did not stop within recorded trajectory')

with zipfile.ZipFile(ARCHIVE) as z:
    traces=[pd.read_csv(z.open(f'evidence/ses_seed{s}/stopping_trace.csv')) for s in SEEDS]
    measured=np.array([int(t.epoch.iloc[-1]) for t in traces])
    actual=np.array([len(pd.read_csv(z.open(f'evidence/aes_seed{s}/results.csv'))) for s in SEEDS])
    for t in traces:
        assert np.array_equal(t.epoch.to_numpy(),np.arange(1,len(t)+1))
    values=np.array([[replay(t,d) for t in traces] for d in DELTAS])
assert np.array_equal(values[3],actual)
assert np.array_equal(measured,[121,162,175])
assert np.array_equal(values,[[116,155,167],[116,155,167],[116,154,167],[110,154,167],[108,142,155]])
means=values.mean(axis=1); sd=values.std(axis=1,ddof=1); baseline=measured.mean()
reduction=(baseline-means)/baseline*100
pd.DataFrame({'delta':DELTAS,**{f'seed_{s}':values[:,i] for i,s in enumerate(SEEDS)},'mean':means,'sample_sd':sd,'reduction_vs_SES_pct':reduction}).to_csv(OUT.parent/'delta_sensitivity_final.csv',index=False)
print(values,means,sd,reduction,sep='\n')

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'axes.labelsize':9,'xtick.labelsize':8.5,'ytick.labelsize':8.5,'axes.linewidth':.65,'pdf.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white','figure.facecolor':'white','text.color':'#192533','axes.labelcolor':'#192533','xtick.color':'#192533','ytick.color':'#192533'})
fig,ax=plt.subplots(figsize=(7.15,3.85))
fig.subplots_adjust(left=.105,right=.985,top=.79,bottom=.18)
x=np.arange(5); colors=['#0072B2','#B9510C','#00866C']; markers=['o','s','^']; mean_color='#263747'; selected='#00866C'
ax.axvspan(2.55,3.45,color='#E4F1ED',zorder=0)
ax.axhline(baseline,color='#687786',ls=(0,(5,3)),lw=1.1,zorder=1)
for i,(c,m,s) in enumerate(zip(colors,markers,SEEDS)):
    ax.scatter(x+.065+i*.105,values[:,i],marker=m,s=35,c=c,linewidths=.6,edgecolors='white',zorder=4)
ax.errorbar(x-.17,means,yerr=sd,fmt='D',color=mean_color,markersize=5.1,capsize=3,elinewidth=1.05,capthick=1.0,zorder=3)
for i,m in enumerate(means):
    # Mean labels aligned at bottom of plotting area to avoid obscuring data.
    ax.text(i,100.6,f'{m:.2f}',ha='center',va='bottom',fontsize=8.2,color=mean_color,fontweight='semibold' if i==3 else 'normal')
ax.text(-.49,100.6,'Mean:',ha='left',va='bottom',fontsize=7.2,color='#53616E')
ax.set_xlim(-.60,4.53); ax.set_ylim(97,182)
ax.set_yticks([100,120,140,160,180]); ax.set_ylabel('Stopping epoch')
ax.set_xticks(x,[f'{d:.4f}' for d in DELTAS]); ax.set_xlabel(r'Minimum-delta threshold ($\Delta_{\min}$)',labelpad=5)
ax.get_xticklabels()[3].set_color(selected); ax.get_xticklabels()[3].set_fontweight('bold')
ax.grid(axis='y',color='#E1E6EB',lw=.55); ax.set_axisbelow(True)
for side in ['top','right']:ax.spines[side].set_visible(False)
ax.tick_params(length=3,pad=4)
handles=[Line2D([],[],marker=m,linestyle='none',color=c,markersize=5.7,label=f'Seed {s}') for c,m,s in zip(colors,markers,SEEDS)]
# Use a true errorbar handle for mean +/- SD in legend.
mean_handle=ax.errorbar([],[],yerr=[],fmt='D',color=mean_color,markersize=4.6,capsize=3,elinewidth=1.05,label='Mean ± sample SD')
handles.extend([mean_handle,Line2D([],[],color='#687786',ls=(0,(5,3)),lw=1.1,label=f'Measured SES mean ({baseline:.2f})'),Patch(facecolor='#E4F1ED',edgecolor='none',label='Experimentally evaluated AES')])
fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.52,.982),ncol=3,frameon=False,fontsize=8.0,handlelength=2.1,columnspacing=1.5,labelspacing=.65,handletextpad=.5)
for ext in ['pdf','png','svg']:
    fig.savefig(OUT.with_suffix('.'+ext),dpi=600 if ext=='png' else None)
