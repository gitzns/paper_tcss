"""Closed-loop experiment. No data downloads or API credentials."""
from pathlib import Path
import json,sys,time
import numpy as np
import networkx as nx
import numba as nb
from numba import njit,prange
ROOT=Path('results')
GRAPHS=['ring','random','small','pref','full']
VIEWS='ATOPM' # pooled, tagged, singleton using own action, private, volume matched
PATHS='SLPFQGDRU' # S steady, L .25, P .75, F step, Q partial ramp, G ramp, D delayed, R return, U uneven
RULES=['cum','fixed','window','bayes','reset','raw','scaled','local','plain','hard']
GRID={'cum':[0],'fixed':[3,6,12,24],'window':[6,12,24,48],'bayes':[.003,.01,.03,.09],
      'reset':[1.5,2.5,3.5,5],'raw':[.15,.45,.9,1.8],'scaled':[.15,.45,.9,1.8],
      'local':[.15,.45,.9,1.8],'plain':[.15,.45,.9,1.8]}
FIELDS='value actual optimal target exploration structural residual late early finish retention strong first10 censored'.split()
def graphs(dom,seed):
    rng=np.random.default_rng(seed);n=len(dom)
    net=np.zeros((5,5,n,n+1),np.int16)
    bank=[nx.watts_strogatz_graph(n,4,0,seed=seed),nx.gnm_random_graph(n,2*n,seed=seed),
          nx.watts_strogatz_graph(n,4,.25,seed=seed),nx.barabasi_albert_graph(n,2,seed=seed),nx.complete_graph(n)]
    for j,G in enumerate(bank):
        for i in range(n):
            a=sorted(G.neighbors(i));b=[z for z in a if dom[z]==dom[i]]
            h=rng.choice(a,len(b),replace=False).tolist() if b else []
            for v,row in enumerate((a,b,a,[],h)):net[j,v,i,:2+len(row)]=[1+len(row),i]+row
    return net
def inputs(block,index):
    n=24;seed={'dev':91301,'test':91302,'cal':91303,'missing':91304}[block]
    r=np.random.default_rng(np.random.SeedSequence([seed,index]))
    perm=r.permutation(n)
    d=np.stack([np.repeat(np.arange(4),6)[perm],np.repeat(np.arange(4),[10,7,5,2])[perm]]).astype(np.int32)
    gseed=int(r.integers(1,2**31-1))
    n1=graphs(d[0],gseed);n2=graphs(d[1],gseed) if block=='test' else n1
    tau=int(r.integers(45,76)) if block in ('test','missing') else 60
    return np.stack([n1,n2]),d,tau,r.random((195,n,9))
@njit(cache=True)
def sim(c,net,dom,U,tau,trace):
    graph=int(c[0]);v=int(c[1]);path=int(c[2]);r=int(c[3]);par=c[4];fallback=int(c[5]);rho=c[6]
    n=len(dom);a=np.zeros((n,4));b=a.copy();score=np.full((n,4),.5)
    pos=a.copy();neg=a.copy();act=np.empty(n,np.int32);hit=np.empty(n,np.int32)
    window=max(1,int(par)) if r==2 else 1
    queue=np.zeros((window,n,4,2),np.int16)
    out=np.zeros(14);out[12]=61;out[13]=1
    short=np.zeros(10);lim=2.**(-1./24)
    # partition requesters into classes compelled to have identical scores. 
    # Structural loss evaluated separately in analysis from graph rows for A.
    for t in range(tau+120):
        u=t-tau+1
        x=0.
        if u>0:
            if path==1:x=.25
            if path==2:x=.75
            if path==3 or path==8:x=1.
            if path==4:x=.75*min(1.,u/59.)
            if path==5:x=min(1.,u/59.)
            if path==6:x=1. if u>=30 else 0.
            if path==7:x=1. if u<=60 else 0.
        high=.55+.30*max(x,1.-x)
        cap=.9*high+.1*.625
        val=0.;correct=0;best=0;chosen=0
        for i in range(n):
            j=-1
            if U[t,i,0]<.1:j=int(4*U[t,i,1])
            else:
                top=-1.;tie=-1.
                for k in range(4):
                    if score[i,k]>top or (score[i,k]==top and U[t,i,2+k]>tie):
                        top=score[i,k];tie=U[t,i,k+2];j=k
            d=dom[i];target=d^1;typ=target if U[t,i,6]<x else d
            act[i]=j;hit[i]=int(U[t,i,7]<.55+.30*(j==typ))
            val+=.55+.30*((j==d)*(1-x)+(j==target)*x);correct+=hit[i]
            chosen+=int(j==target)
            best+=int((x<=.5 and j==d) or (x>=.5 and j==target))
        val/=n
        if u>0 and trace.shape[1]==9:
            # Optional passive recorder for a full-network, pooled policy.
            j0=dom[0]
            top0=score[0].max()
            trace[u-1,4]=.025+.9*(score[0,j0]==top0)/np.sum(score[0]==top0)
            trace[u-1,5]=act[0]==j0
            trace[u-1,6]=np.sum(act==j0)
            trace[u-1,7]=np.sum((act==j0)*hit)
            trace[u-1,8]=hit[0]
        lm=0.;alarm_count=0
        for i in range(n):
            N=np.zeros(4,np.int32);H=np.zeros(4,np.int32)
            view=v;freeze=False;decay=False
            if fallback>=0 and fallback!=4 and U[t,0,8]>=rho:
                if fallback==0:view=0
                if fallback==1:freeze=True
                if fallback==2:view=3
                if fallback==3:decay=True
            if freeze:
                lm+=1.
                continue
            for z in range(1,net[graph,view,i,0]+1):
                h=net[graph,view,i,z]
                if decay or (fallback==4 and U[t,h,8]>=rho):continue
                j=act[h];N[j]+=1;H[j]+=hit[h]
            if view==2:
                for j in range(4):
                    if j!=act[i] or N[j]!=1:N[j]=0;H[j]=0
            mx=0.
            if r>=4:
                for j in range(4):
                    mu=score[i,j];err=H[j]-N[j]*mu
                    mem=.85;slack=.075*N[j]
                    if r==4:mem=1.
                    if r>=6 and N[j]>0:
                        var=N[j]*mu*(1-mu)
                        if r!=8:var*=1.+(N[j]-1.)/(3.+a[i,j])
                        err/=np.sqrt(var+.05);slack=.35
                    pos[i,j]=max(0.,mem*pos[i,j]+err-slack)
                    neg[i,j]=max(0.,mem*neg[i,j]-err-slack)
                    mx=max(mx,pos[i,j],neg[i,j])
            lam=1.
            if r==1:lam=2.**(-1./par)
            if (r==4 or r==9) and mx>=par:
                lam=0.
                for j in range(4):pos[i,j]=0.;neg[i,j]=0.
            if r>=5 and r<=8:
                th=.8 if r==5 else 1.5
                lam=max(.3,lim*np.exp(-par*max(0.,mx-th)))
            lm+=lam;alarm_count+=int(lam<.80)
            for j in range(4):
                if r==3:
                    v0=score[i,j];odds=v0/(1.-v0)*((.85/.55)**H[j])*((.15/.45)**(N[j]-H[j]))
                    score[i,j]=par+(1.-2.*par)*odds/(1.+odds)
                else:
                    if r==2:
                        a[i,j]-=queue[t%window,i,j,0];b[i,j]-=queue[t%window,i,j,1]
                        queue[t%window,i,j,0]=N[j];queue[t%window,i,j,1]=H[j]
                    rate=lam
                    if r==7:rate=max(.3,lim*np.exp(-par*max(0.,max(pos[i,j],neg[i,j])-1.5)))
                    a[i,j]=rate*a[i,j]+N[j];b[i,j]=rate*b[i,j]+H[j]
                    score[i,j]=(1.+b[i,j])/(2.+a[i,j])
        if 1<=u<=60:
            out[0]+=val/60;out[1]+=correct/n/60;out[2]+=best/n/60;out[3]+=chosen/n/60
            out[4]+=(high-cap)/60;out[6]+=(cap-val)/60
            if u<=15:out[8]+=val/15
            if u>=46:out[9]+=val/15
            out[10]+=lm/n/60;out[11]+=alarm_count/n/60
            short[u%10]=cap-val
            if u>=10 and out[13]>0. and short.sum()<=.20+1e-12:
                out[12]=u;out[13]=0.
        if u>60:out[7]+=val/60
        if u>0 and trace.shape[0]>0:
            trace[u-1,0]=val;trace[u-1,1]=best/n;trace[u-1,2]=lm/n;trace[u-1,3]=alarm_count/n
    return out
@njit(parallel=True,cache=True)
def batch(C,N,D,T,U,keep):
    R=len(T);K=len(C);o=np.zeros((R,K,14));tr=np.zeros((R,K,120 if keep else 0,4))
    for k in prange(R*K):
        i=k//K;j=k%K;s=int(C[j,2]==8)
        o[i,j]=sim(C[j],N[i,s],D[i,s],U[i],T[i],tr[i,j])
    return o,tr
def factorial(block,lock):
    if block=='dev':
        for g in ['small','full']:
            for p in 'SLPFQG':
                if p=='L':continue
                for r,grid in GRID.items():
                    for h in grid:yield g,'T',p,r,h,-1,1.
    if block=='cal':
        for g in ['small','full']:
            yield g,'T','S','scaled',lock['scaled'],-1,1.
            for h in [1.5,2.,2.5,3.,3.5,4.,4.5,5.,5.5,6.]:yield g,'T','S','hard',h,-1,1.
    if block=='test':
        for g in GRAPHS:
            for p in PATHS:
                for v in 'AT':
                    for r in RULES:yield g,v,p,r,lock[r],-1,1.
                    for h in GRID['fixed']:
                        if h!=lock['fixed']:yield g,v,p,'fixed',h,-1,1.
                for v in 'OM':yield g,v,p,'scaled',lock['scaled'],-1,1.
        for p in PATHS:yield 'full','P',p,'scaled',lock['scaled'],-1,1.
    if block=='missing':
        for p in 'SFG':
            for f in range(5):
                for rho in [0.,.1,.25,.5,1.]:yield 'full','T',p,'scaled',lock['scaled'],f,rho
def ceiling(net,dom,v):
    # max fraction sharing a primary skill after full shift for each identical reporting group
    if v!=0:return 0.
    groups={}
    for i,row in enumerate(net):
        ids=tuple(sorted(row[1:row[0]+1]))
        groups.setdefault(ids,[]).append(dom[i])
    return .27*(1-sum(np.bincount(a).max() for a in groups.values())/len(dom))
def experiment(block,R,lock):
    tic=time.time();spec=list(factorial(block,lock));print(block,len(spec),R,flush=True)
    C=np.array([(GRAPHS.index(g),VIEWS.index(v),PATHS.index(p),RULES.index(r),h,f,q) for g,v,p,r,h,f,q in spec])
    res=[];path=0.;tau=[]
    for start in range(0,R,16):
        N,D,T,U=map(np.stack,zip(*(inputs(block,i) for i in range(start,min(R,start+16)))))
        o,tr=batch(C,N,D,T,U,block=='test')
        if block=='test':
            for w in range(len(T)):
                for s0,p in enumerate('FU'):
                    for gg in range(5):
                        mask=(C[:,0]==gg)&(C[:,1]==0)&(C[:,2]==PATHS.index(p))
                        cost=ceiling(N[w,s0,gg,0],D[w,s0],0)
                        o[w,mask,5]=cost;o[w,mask,6]-=cost
        res.append(o);path+=tr.sum(0);tau.extend(T)
        if (start+16)%128==0:print(block,start+16,round(time.time()-tic,2),flush=True)
    a=np.concatenate(res)
    assert np.isfinite(a).all()
    np.savez_compressed(ROOT/(block+'.npz'),values=a,keys=[json.dumps(k) for k in spec],metrics=FIELDS,paths=path/R,tau=tau)
    if block in ('dev','cal'):
        y=a.mean(0)
        for r in (GRID if block=='dev' else ['hard']):
            if block=='dev':
                perf={p:y[[k[3]==r and k[4]==p for k in spec],0].mean() for p in GRID[r]}
            else:
                target=y[[k[3]=='scaled' for k in spec],11].mean()
                perf={p:-abs(y[[k[3]=='hard' and k[4]==p for k in spec],11].mean()-target) for p in sorted({k[4] for k in spec if k[3]=='hard'})}
                print('alarm target',target,flush=True)
            lock[r]=max(perf,key=perf.get)
            print(r,lock[r],np.round(list(perf.values()),6),flush=True)
        (ROOT/'lock.json').write_text(json.dumps(lock,indent=2))
    print('finished',block,round(time.time()-tic,2),flush=True)
if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    nb.set_num_threads(int(sys.argv[2]) if len(sys.argv)>2 else 4)
    for b in (['dev','cal','test','missing'] if sys.argv[1]=='all' else [sys.argv[1]]):
        l={} if b=='dev' else json.loads((ROOT/'lock.json').read_text())
        experiment(b,dict(dev=192,cal=192,test=512,missing=256)[b],l)
