"""Two observation experiments and exact intermittent-label benchmark."""
from pathlib import Path
import numpy as np
import networkx as nx
import csv
from scipy.stats import t
ROOT=Path('results')
def save(name,h,rows):
    with (ROOT/(name+'.csv')).open('w',newline='',encoding='utf8') as f:
        w=csv.writer(f);w.writerow(h.split());w.writerows(rows)
def interval(x):
    m=x.mean();e=x.std(ddof=1)/np.sqrt(len(x))*t.ppf(.975,len(x)-1)
    return [m,m-e,m+e]
def orient(s):return np.where(abs(s)<1e-9,.5,(s>0).astype(float))
def risk(p,q,r,T=60):
    p,q=max(p,q),min(p,q)
    up=r*p*(1-q);dn=r*q*(1-p)
    f=np.ones(1)
    for i in range(T):f=np.convolve(f,[dn,1-up-dn,up])
    val=f[:T].sum()+f[T]*.5
    bound=.5*(1-(np.sqrt(up)-np.sqrt(dn))**2)**T
    assert .5*(1-r)**T-1e-12<=val<=bound+1e-12
    return val,bound
def exact():
    rows=[];pmfs=[];levels=[]
    def freq(x):
        p=.85-.3*x;q=.55+.3*x
        v=np.ones((1,1))
        for i in range(60):
            a=np.zeros((i+2,i+2))
            a[1:,:-1]+=(1-p)*(1-q)*v;a[:-1,:-1]+=(p*(1-q)+q*(1-p))*v;a[:-1,1:]+=p*q*v
            v=a
        return v,np.bincount(np.indices(v.shape).sum(axis=0).ravel(),weights=v.ravel())
    f0,c0=freq(0)
    for x in [0,.1,.2,.25,.3,.4,.5,.75,1.]:
        p=.85-.3*x;q=.55+.3*x
        f,c=freq(x)
        pmfs.append([x,.5+.25*abs(f-f0).sum(),.5+.25*abs(c-c0).sum()])
        for r in np.arange(101)/100:rows.append([x,r,*risk(p,q,r)])
        if x<.5:
            D=(np.sqrt(p*(1-q))-np.sqrt(q*(1-p)))**2
            lo=0.;hi=1.
            for _ in range(50):
                m=(lo+hi)/2
                if risk(p,q,m)[0]>.1:lo=m
                else:hi=m
            levels.append([x,hi if risk(p,q,1)[0]<=.1 else 'unattainable',(1-.2**(1/60))/D])
    save('thresholds','shift exact_rho sufficient_rhs',levels)
    save('risk','shift rho error bound',rows)
    save('detection','shift complete concordance',pmfs)
def logs(n,x,u,idx,chunk):
    # Paired directions, true profile p vs q for the focus requester (index 0).
    rng=np.random.default_rng(np.random.SeedSequence([91401,n,int(x*100),idx]))
    N=240;dom=np.arange(n)%4
    p=.85-.3*x;q=.55+.3*x
    uq=rng.random((chunk,N,n));uy=rng.random((chunk,N,n))
    query=uq<u;I=query[:,:,0].astype(float);single=I*(query.sum(2)==1)
    log1=np.log(p/q);log0=np.log((1-p)/(1-q))
    group=query[:,:,dom==0].sum(2)
    vals=[]
    for sign in (1,-1):
        probs=np.choose(dom,[p,q,.55,.55] if sign==1 else [q,p,.55,.55])
        success=(uy<probs)&query;H=success.sum(2);Y=success[:,:,0];h=success[:,:,dom==0].sum(2)
        scores=[np.zeros_like(I),single*(Y*log1+(1.-Y)*log0),
            I*(Y*log1+(1.-Y)*log0),h*log1+(group-h)*log0]
        # Nonoverlapping adjacent pairs. Test using estimated p_i against the midpoint.
        pair=(I[:,1::2]-I[:,::2])*(H[:,1::2]-H[:,::2])/(2*u*(1-u))-(p+q)*.5
        cum=[np.cumsum(w,axis=1) for w in [*scores,pair]]
        vals.append(np.stack([np.stack([orient(sign*w[:,z//(2 if j==4 else 1)-1]) for j,w in enumerate(cum)],1) for z in [60,240]],1))
    return .5*(vals[0]+vals[1])
def replay(R=4096):
    rows=[];raw={}
    for n in [8,24,48]:
        for x in [0.,.25]:
            for mode,u in [('uniform',.25),('target',1/n)]:
                vals=np.concatenate([logs(n,x,u,i,64) for i in range(R//64)])
                raw[f'{n}_{x}_{mode}']=vals
                for t,T in enumerate([60,240]):
                    for j,v in enumerate(['public','singleton','private','domain','contrast']):
                        rows.append([n,x,mode,u,T,v,*interval(vals[:,t,j]),T*u*(1-u)**(n-1)])
    save('replay','n x mode u T view acc lo hi expected_singletons',rows)
    np.savez_compressed(ROOT/'replay.npz',**raw)
def layout(k):
    B=np.eye(24,dtype=int)
    for t0 in range(12):
        a=2*t0;b=(a+2)%24
        B[a,a+1]=B[a+1,a]=1
        B[a:a+2,b:b+2]=1;B[b:b+2,a:a+2]=1
    for r in range(k):
        a=4*r;b=a+2;c=a+12;d=c+2
        for i,j in [(a,b),(c,d)]:B[i,j]=B[j,i]=0
        for i,j in [(a,c),(b,d)]:B[i,j]=B[j,i]=1
    return B
def network(R=4096):
    # Rows always balanced. Central signed quadratic detector compares covariances.
    z=np.tile([1.,-1.],12);rows=[];desc=[];raw={}
    for k in range(4):
        B=layout(k)
        assert (B.sum(1)==6).all() and (B@z==0).all() and np.array_equal(B.T,B)
        D=(B*z)@B.T
        same=np.all(B[:,None,:]==B[None,:,:],axis=2)
        frac=np.mean(same.sum(1)>1)
        G=nx.from_numpy_array(B-np.eye(24))
        assert nx.is_connected(G)
        desc.append([k,frac,np.linalg.matrix_rank(B),np.linalg.norm(D),nx.average_clustering(G),nx.average_shortest_path_length(G),int(np.all(same@z==0))])
        raw['B'+str(k)]=B
        for x in [0.,.25]:
            p=.85-.30*x;q=.55+.30*x;u=.25
            s0=.5*(p+q)*u
            offset=.5*(u*p*(1-u*p)+u*q*(1-u*q))*np.trace(D@B@B.T)
            samples=[]
            for batch in range(R//64):
                rng=np.random.default_rng(np.random.SeedSequence([91402,int(100*x),batch]))
                A=rng.random((64,240,24))<u;U=rng.random(A.shape)
                val=[]
                for sign in [1,-1]:
                    W=(A&(U<np.where(sign*z>0,p,q))).astype(float)
                    # Evaluate actual joint summaries, not individual data, for both observers.
                    H=np.einsum('bti,ji->btj',W,B,dtype=float)
                    cen=H-6*s0
                    joint=(np.einsum('bti,ij->btj',cen,D)*cen).sum(2)-offset
                    local=cen[:,:,0]
                    # One row's high-count rule is a negative control; ties receive half.
                    val.append(np.stack([np.stack([orient(sign*w[:,:r].sum(1)) for w in (local,joint)],1) for r in [60,240]],1))
                samples.append((val[0]+val[1])/2)
            y=np.concatenate(samples)
            raw[f'k{k}_{x}']=y
            for j,T in enumerate([60,240]):
                for r,mode in enumerate(('local','joint')):
                    rows.append([k,x,T,mode,*interval(y[:,j,r])])
    save('networks','k twin_share rank norm clustering path_length reversible',desc)
    save('network_test','k x T view acc lo hi',rows)
    np.savez_compressed(ROOT/'network_test.npz',**raw)
if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    exact();print('Exact risk complete',flush=True)
    replay();print('Replay complete',flush=True)
    network();print('Graph experiment complete',flush=True)
