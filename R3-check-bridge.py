"""Read-only check of the count-law bounds, Table VI, and monitored frequencies.
Run next to the extracted R3 files, or pass the path to R3-Replication.zip.
Only NumPy is needed. No simulation or model selection takes place here.
"""
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO, StringIO
from csv import DictReader
import sys
import numpy as np
z=ZipFile(sys.argv[1]) if len(sys.argv)>1 else None
def read(k):
    name='results/'+k
    return z.read(name) if z else Path(name).read_bytes()
def rows(k):
    return list(DictReader(StringIO(read(k+'.csv').decode('utf-8-sig'))))
def confirm(a,b,decimals=2):
    if f'{a:.{decimals}f}'!=f'{b:.{decimals}f}':
        raise AssertionError((a,b,decimals))
def parity_bounds():
    data=np.load(BytesIO(read('parity.npz')),allow_pickle=False)
    for cols,truth in [([0,2,4],(.106286,.99118536,9.55,29.39)),(list(range(6)),(.109597,.98558941,4.59,20.93))]:
        _,inverse=np.unique(data['patterns'][:,cols],axis=0,return_inverse=True)
        p,q=[np.bincount(inverse.ravel(),weights=r) for r in data['weights']]
        tv=.5*np.abs(p-q).sum()
        a=np.sqrt(p*q).sum()
        low=50*(1-np.sqrt(1-a**120))
        high=50*a**60
        for t,v,d in zip((tv,a,low,high),truth,[6,8,2,2]):
            confirm(t,v,d)
        print(len(cols),'rows. TV, affinity, error bounds (%), loss bounds (pp)',tv,a,low,high,.27*low,.27*high)
    confirm(.27*low,1.24)
    confirm(.27*high,5.65)
def recover():
    data=rows('test_means')
    fixed=rows('probes')
    logs=rows('passive')
    for x,paths,oracle,expect in [
      (0.,'SF',.8275,[13.50,8.63,2.46,.01,10.10,3.49,20.25,7.19,2.39]),
      (.25,'LP',.76,[6.75,5.57,3.61,.77,5.79,3.36,13.50,6.76,3.22])]:
        K=.9*(.30-.60*x)
        scores=[50.]
        for rowset,column,rules in [(fixed,'accuracy',['INH','private','tagged']),(logs,'acc',['conditional','private'])]:
            for rule in rules:
                scores.append(next(float(row[column]) for row in rowset if float(row['x'])==x and row['horizon']=='60' and row['rule']==rule))
        loss=[K*(100.0-a) for a in scores]
        for v in 'APT':
            means=[float(r['value']) for r in data if r['path'] in paths and r['graph']=='full' and r['view']==v and r['rule']=='scaled' and r['parameter']=='1.8']
            assert len(means)==2
            loss.append(100*(oracle-np.mean(means)))
        for a,b in zip(loss,expect):confirm(a,b)
        print(paths,'accuracy (%)',np.round(scores,2),'loss (pp)',np.round(loss,2))
    for rule,par,expect in [('hard','1.5',10.43),('scaled','1.8',11.09)]:
        values=[float(r['strong']) for r in rows('cal_means') if r['rule']==rule and r['parameter']==par]
        confirm(100*np.mean(values),expect)
if __name__=='__main__':
    parity_bounds()
    recover()
    print('PASS')
