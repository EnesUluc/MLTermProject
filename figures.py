"""Reproduce paper diagnostics from saved predictions. No fitting or model selection."""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
r=Path(__file__).parent/'results'
o=r/'analysis'
o.mkdir(exist_ok=True)
d=pd.read_csv(r/'final/predictions.csv')
y=d['Trophic.Niche']
a=d.MLP==y
b=d.LogReg11==y
z=pd.DataFrame(dict(family=d.Family1,mlp=a,linear=b,both=a&b,neither=~a&~b,mlp_only=a&~b,linear_only=b&~a))
g=z.groupby('family').sum()
g['n']=d.Family1.value_counts()
g['gain']=g.mlp-g.linear
g.sort_values('gain').to_csv(o/'families.csv')
print(g.sum(), (g.gain>0).sum(),(g.gain<0).sum(),(g.gain==0).sum())
c=pd.DataFrame(index=sorted(y.unique()))
for model in ['MLP','LogReg11']:
 m=pd.read_csv(r/'final'/f'{model}_counts.csv',index_col=0)
 tp=pd.Series(np.diag(m),index=m.index)
 c[model]=2*tp/(m.sum()+m.sum(axis=1))
 c[model+'_hits']=tp
c['n']=y.value_counts()
c['gap']=c.MLP-c.LogReg11
c=c.sort_values('gap')
print(c.round(4))
c.to_csv(o/'class_contrasts.csv')
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(figsize=(4.35,3.1),layout='constrained')
idx=np.arange(len(c))
ax.hlines(idx,c.MLP,c.LogReg11,color='#9ca9b0',lw=2)
ax.scatter(c.LogReg11,idx,marker='s',color='#c45a21',label='Logistic (11)',s=26)
ax.scatter(c.MLP,idx,facecolor='white',edgecolor='#006664',linewidth=1.6,label='MLP (14)',s=28)
ax.set_yticks(idx,c.index);ax.set_xlim(-.04,1.01);ax.grid(axis='x',alpha=.22);ax.set_xlabel('F1 on held-out families')
ax.legend(ncol=2,loc='lower center',bbox_to_anchor=(.5,1.01),frameon=False,fontsize=8)
fig.savefig(o/'contrast.pdf')
fig,ax=plt.subplots(figsize=(4.25,2.9),layout='constrained')
ax.scatter(g.n,g.gain,color='#006664',s=18)
for f in ['Estrildidae','Pittidae','Turdidae','Tyrannidae','Procellariidae']:
 x,t=g.loc[f,['n','gain']]
 ax.annotate(f,(x,t),xytext=(-3 if x>250 else 4,4 if f!='Procellariidae' else -11),textcoords='offset points',fontsize=8,ha='right' if x>250 else 'left')
ax.set(xlabel='Species per family',ylabel='Additional correct predictions',ylim=(-19,61))
ax.axhline(0,color='gray',lw=.8,ls='--')
fig.savefig(o/'families.pdf')
