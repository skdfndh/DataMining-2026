import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import OUT

plt.rcParams.update({'font.family':'Times New Roman','font.size':10,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.edgecolor':'#8A99A5','axes.linewidth':.6,
                     'text.color':'#16344A','xtick.color':'#28465B','ytick.color':'#28465B'})
blue, teal, orange = '#285988','#00857B','#D65B30'
palette = [blue,teal,orange,'#8265A5','#B68D29','#59965C']


def panel():
    fig, axes = plt.subplots(1,2,figsize=(9.6,3.0),layout='constrained')
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis='y',alpha=.2)
    return fig,axes


def export(fig, name):
    fig.savefig(OUT/(name+'.png'), dpi=240)
    plt.close(fig)


def draw():
    fig,(a,b)=panel()
    x = pd.read_csv(OUT/'cluster.csv')
    for (name, group), col in zip(x.groupby('mapped'),palette):
        a.scatter(group.pc1,group.pc2,label=name,s=8,color=col,alpha=.8)
    a.set(xlabel='PC 1',ylabel='PC 2')
    a.legend(frameon=False,ncol=3,fontsize=8,loc='upper center',bbox_to_anchor=(.5,1.23))
    runs = np.array(json.loads((OUT/'cluster.json').read_text())['runs'])
    b.bar(np.arange(1,31),runs,color=np.where(runs==runs.min(),teal,'#9CB5C8'))
    b.set(xlabel='Valid initialization',ylabel='Within-cluster sum of squares',ylim=(0,70))
    export(fig,'cluster')
    fig,axes=panel()
    for a,name in zip(axes,['hazelnut','zipper']):
        df=pd.read_csv(OUT/(name+'.csv'))
        t=json.loads((OUT/(name+'.json')).read_text())['patch']['threshold']
        for i,(cl,col) in enumerate([('Normal',blue),('Defect',orange)]):
            v=df.loc[df.label==i,'patch']
            a.scatter(v,i+np.random.default_rng(2026).uniform(-.13,.13,len(v)),s=19,color=col,alpha=.8)
        a.axvline(t,color=teal,ls='--',lw=1.3,label=f'Threshold = {t:.3f}')
        a.set(yticks=[0,1],yticklabels=['Normal','Defect'],ylim=(-.6,1.55),xlabel='Patch score',title=name.capitalize())
        a.legend(loc='lower right',frameon=False)
    export(fig,'images')
    fig,(a,b)=panel()
    w=pd.read_csv(OUT/'weather.csv',parse_dates=['date'])
    day=w[w.date.dt.strftime('%m-%d')=='06-18']
    a.plot(day.date.dt.hour+day.date.dt.minute/60,day.true,color=blue,label='Observed')
    a.plot(day.date.dt.hour+day.date.dt.minute/60,day.ridge,color=orange,ls='--',lw=1,label='Forecast')
    a.set(xlabel='Hour of day (18 June)',ylabel='CO2 (ppm)',xticks=np.arange(0,25,4))
    a.legend(frameon=False)
    for col,color,label in [('persistence',blue,'Persistence'),('ridge',teal,'Ridge')]:
        e=np.sort(np.abs(w[col]-w.true))
        b.plot(e,np.arange(1,len(e)+1)/len(e),color=color,label=label)
    b.set(xlabel='Absolute error (ppm)',ylabel='Cumulative proportion',xlim=(0,10),ylim=(0,1.03))
    b.legend(frameon=False,loc='lower right')
    export(fig,'weather')
    fig,(a,b)=panel()
    df=pd.read_csv(OUT/'thyroid.csv')
    order=np.argsort(-df.knn15.to_numpy())
    y=df.label.to_numpy()[order]
    end=np.r_[np.diff(df.knn15.to_numpy()[order])!=0,True]
    tp=y.cumsum()[end]
    fp=(1-y).cumsum()[end]
    a.plot(fp/fp[-1],tp/tp[-1],color=teal)
    a.plot([0,1],[0,1],ls='--',lw=.8,color='grey')
    a.set(xlabel='False positive rate',ylabel='True positive rate',title='ROC')
    b.plot(tp/tp[-1],tp/(tp+fp),color=blue)
    b.axhline(y.mean(),ls='--',color='grey',lw=.8)
    b.set(xlabel='Recall',ylabel='Precision',title='Precision vs. recall')
    k=int(np.flatnonzero((tp+fp)==df.knn15_pred.sum())[0])
    a.scatter(fp[k]/fp[-1],tp[k]/tp[-1],color=orange,zorder=3)
    b.scatter(tp[k]/tp[-1],tp[k]/(tp[k]+fp[k]),color=orange,zorder=3)
    export(fig,'thyroid')


if __name__ == '__main__':
    draw()
