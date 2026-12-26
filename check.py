"""Run from the repository root. Verify numerical invariants after extraction or rerun."""
import numpy as np
import csv,json
import teams as t
import probes as p
import analyze as a
from itertools import product
from collections import defaultdict
def joint(B,s):
    # Exhaustive three-category enumeration for a tiny balanced system.
    law=defaultdict(float)
    for events in product(range(3),repeat=B.shape[1]):
        E=np.array(events);r=.7+.15*s
        prob=np.prod(np.where(E==0,.75,.25*np.where(E==1,1-r,r)))
        law[tuple(B@(E>0))+tuple(B@(E==2))]+=prob
    return law
def check():
    for B in (np.ones((4,4),int),np.eye(4,dtype=int),np.array([[1,1,0,0],[0,1,1,0],[0,0,1,1],[1,0,0,1]])):
        for z in [np.array([1,-1,1,-1]),np.array([1,1,-1,-1])]:
            L=joint(B,z);R=joint(B,-z)
            equal=max(abs(L[k]-R[k]) for k in L)<1e-12
            assert equal==bool(np.all(np.all(B.T[:,None]==B.T[None,:],axis=2)@z==0))
    for k in range(4):
        B=p.layout(k)
        z=np.tile([1,-1],12)
        assert np.all(B@z==0) and np.all(B.sum(0)==6)
        assert np.linalg.matrix_rank(B)==10+2*k
    for x in [0,.25,.5]:
        r=[p.risk(.85-.30*x,.55+.30*x,u)[0] for u in np.arange(101)/100]
        assert np.max(np.diff(r))<1e-11
    net,d,tau,U=t.inputs('test',5)
    def run(r,h):
        return t.sim(np.array([2,1,3,r,h,-1,1.]),net[0],d[0],U,tau,np.zeros((0,4)))
    assert np.array_equal(run(6,0),run(1,24))
    z,K,V=a.load('test')
    assert V.shape==(512,1269,14)
    assert np.array_equal(V[5,K.index(('small','T','F','scaled',1.8,-1,1.))],run(6,1.8))
    for j,k in enumerate(K):
        if k[2] in 'FU':
            assert np.allclose(V[:,j,0]+V[:,j,4:7].sum(1),.85)
    z,K,V=a.load('missing')
    for path in 'SFG':
        X=V[:,[k[2]==path and k[-1]==1. for k in K]]
        assert np.all(X==X[:,0:1])
    with (t.ROOT/'primary.csv').open() as f: rows=list(csv.DictReader(f))
    assert len(rows)==15
    assert all(float(row['lo'])>0 if row['comparator']!='fixed' or row['graph']=='full' else float(row['hi'])<0 for row in rows)
    print('All checks passed.')
if __name__=='__main__':check()
