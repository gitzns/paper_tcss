"""Rebuild all journal figures from the numerical archive."""
from pathlib import Path
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
root=Path('results')
out=Path('figures')
out.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':8,'font.family':'DejaVu Sans','axes.titleweight':'bold',
    'axes.labelsize':8,'axes.titlesize':8.5,'legend.fontsize':7.2,'lines.linewidth':1.35,'lines.markersize':4,
    'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,'axes.edgecolor':'#394455',
    'xtick.major.size':2.5,'ytick.major.size':2.5,'pdf.fonttype':42,'ps.fonttype':42,
    'legend.frameon':False,'axes.axisbelow':True,'axes.titlepad':6})
navy='#162D46';teal='#007976';red='#BC4A1A';gray='#576678';purple='#7C4A86'
styles=[(teal,'-','o'),(red,'--','s'),(navy,'-.','^'),(purple,':','D'),(gray,(0,(4,2,1,2)),'x')]
def table(name,**fil):
    with (root/(name+'.csv')).open() as f:
        return [r for r in csv.DictReader(f) if all(r[k]==str(v) for k,v in fil.items())]
def col(rows,k):return np.array([float(r[k]) for r in rows])
def draw(a,x,y,i,l,me=1):
    c,ls,m=styles[i]
    a.plot(x,y,c=c,ls=ls,marker=m,markevery=me,label=l)
def axes():
    f,ax=plt.subplots(1,3,figsize=(7.12,2.26))
    f.subplots_adjust(.063,.205,.988,.862,wspace=.375)
    for a in ax:a.grid(axis='y',color='#DCE2E8',lw=.48)
    return f,ax
def done(f,k):
    for e in ('pdf','eps','png'):f.savefig(out/(k+'.'+e),dpi=500)
    plt.close(f)
def leg(a,loc):a.legend(loc=loc,handlelength=1.9,borderaxespad=.18,labelspacing=.32,handletextpad=.4)
def probe():
    f,(a,b,c)=axes()
    d=table('detection')
    for i,k,l in [(0,'complete','All counts'),(1,'concordance','Agreement')]:
        draw(a,col(d,'shift'),100*col(d,k),i,l)
    a.set(title='(a)  Change vs. baseline',xlabel='Demand shift x',ylabel='Detection accuracy (%)',ylim=(49,68),xticks=[0,.25,.5,.75,1])
    leg(a,'lower center')
    for i,k,l in [(0,'error','Exact'),(1,'bound','Upper bound')]:
        d=table('risk',shift=.25)
        draw(b,col(d,'rho'),100*col(d,k),i,l,20)
    b.axhline(10,color=gray,lw=.9,ls=':')
    b.set(title='(b)  Reflected demands',xlabel='Label probability',ylabel='Direction error (%)',ylim=(0,53),xticks=[0,.25,.5,.75,1])
    leg(b,'upper right')
    for i,k,mode,l in [(0,'contrast','uniform','Contrast'),(1,'singleton','uniform','Singleton'),(2,'singleton','target','Targeted singleton')]:
        d=table('replay',x=0.,T=240,mode=mode,view=k)
        draw(c,col(d,'n'),100*col(d,'acc'),i,l)
    c.set(title='(c)  Own action retained',xlabel='Requesters',ylabel='Direction accuracy (%)',xticks=[8,24,48],ylim=(46,109))
    c.set_ylim(46,113);c.set_yticks([50,65,80,95])
    leg(c,'upper right')
    done(f,'fig1')
def network():
    f,ax=plt.subplots(1,3,figsize=(7.12,2.26),gridspec_kw={'width_ratios':[1,1,1.22]})
    f.subplots_adjust(.058,.205,.982,.862,wspace=.38)
    d=np.load(root/'network_test.npz')
    for a,k,l in zip(ax,[0,3],['(a)  Paired ring','(b)  Three switches']):
        B=d['B'+str(k)];Y=B.copy();Y[(B==1)&(d['B0']==0)]=2
        a.imshow(Y,cmap=ListedColormap(['#FFFFFF',navy,red]),vmin=0,vmax=2,interpolation='none')
        a.set(title=l,xlabel='Reporter',ylabel='Receiver',xticks=[0,11,23],yticks=[0,11,23],
              xticklabels=[1,12,24],yticklabels=[1,12,24])
        for s in a.spines.values():s.set_visible(True);s.set_linewidth(.5)
    a=ax[-1];a.grid(axis='y',color='#DCE2E8',lw=.48)
    for i,x,view,label in [(0,0.,'joint','Joint, full'),(1,.25,'joint','Joint, partial'),(2,0.,'local','Local, full')]:
        r=table('network_test',T=60,view=view,x=x)
        draw(a,col(r,'k'),100*col(r,'acc'),i,label)
    a.set(title='(c)  Same row composition',xlabel='Switches',ylabel='Direction accuracy (%)',xticks=range(4),ylim=(45,93))
    a.set_ylim(45,101);a.set_yticks([50,60,70,80,90,100])
    leg(a,'upper left')
    done(f,'fig2')
def teams():
    z=np.load(root/'test.npz')
    path=dict(zip([tuple(json.loads(k)) for k in z['keys']],z['paths']))
    f,ax=axes()
    for a,g,l in zip(ax,['small','full'],['(a)  Small-world network','(b)  Complete network']):
        for i,r,h,label in [(0,'scaled',1.8,'Scaled'),(1,'fixed',3,'Fixed 3'),(2,'fixed',12,'Fixed 12')]:
            y=path[g,'T','F',r,h,-1,1.][:60,0]
            draw(a,np.arange(1,61),y*100,i,label,10)
        a.set(title=l,xlabel='Round after step',ylabel='Expected success (%)',xlim=(1,60),ylim=(54,85),xticks=[1,20,40,60])
        leg(a,'lower right')
    a=ax[2]
    for i,v,l in [(0,2,'Private'),(1,1,'Freeze'),(2,0,'Pool'),(3,4,'Sender loss')]:
        d=table('missing_means',path='F',fallback=v)
        draw(a,col(d,'rho'),100*col(d,'value'),i,l)
    a.set(title='(c)  Incomplete labels',xlabel='Label probability',ylabel='Expected success (%)',ylim=(61,80),xticks=[0,.25,.5,.75,1])
    a.set_ylim(56,80)
    leg(a,'lower right')
    done(f,'fig3')
if __name__=='__main__':probe();network();teams()
