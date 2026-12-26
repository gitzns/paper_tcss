"""Additional diagnostics, all on the same 512 test worlds as teams.py."""
from teams import *
from probes import save,interval,orient
def analyze():
    z=np.load(ROOT/'test.npz')
    lock=json.loads((ROOT/'lock.json').read_text())
    slope=lock['scaled']
    ix={tuple(json.loads(k)):i for i,k in enumerate(z['keys'])}
    V=z['values']
    gdata=[]; swaps=[]; rec=[]
    for w in range(len(V)):
        net,d,tau,U=inputs('test',w)
        nd=d[0]
        for gi,g in enumerate(GRAPHS):
            B=np.zeros((24,24))
            for i,row in enumerate(net[0,gi,0]):B[i,row[1:row[0]+1]]=1
            same=np.all(B[:,None,:]==B[None,:,:],axis=2)
            proportion=np.mean(np.sum(B*(nd[:,None]==nd[None,:]),axis=1)/B.sum(1))
            paired=np.all(np.array([np.bincount(nd[b],minlength=4) for b in same])@np.array([[1,0],[-1,0],[0,1],[0,-1]])==0)
            gdata.append([w,g,B.sum(1).mean()-1,proportion,np.mean(B.sum(1)==1),np.mean(same.sum(1)>1),np.linalg.matrix_rank(B),int(paired)])
        v=[]
        for k in [0,3,6]:
            tag=nd.copy()
            for j in range(4):tag[np.where(nd==j)[0][:k]]^=1
            filt=net[0].copy()
            for i in range(24):
                peers=np.where(tag==tag[i])[0]
                filt[4,1,i,:7]=[6,i]+[j for j in peers if i!=j]
            val=sim(np.array([4,1,3,6,slope,-1,1.]),filt,nd,U,tau,np.zeros((0,4)))[0]
            cap=.8275-.27*min(k,6-k)/6
            v.append(val);swaps.append([w,k,val,cap,cap-val])
        assert v[0]==v[2]==V[w,ix['full','T','F','scaled',slope,-1,1.],0]
        for x,paths in [(0.,'SF'),(.25,'LP')]:
            p=.85-.3*x;q=.55+.3*x
            results=[]
            for sign,path in zip([1,-1],paths):
                log=np.zeros((120,9))
                obs=sim(np.array([4,0,PATHS.index(path),6,slope,-1,1.]),net[0],nd,U,tau,log)
                assert np.array_equal(obs[:5],V[w,ix['full','A',path,'scaled',slope,-1,1.],:5])
                pi,I,N,H,Y=log[:,4:].T
                l=I*(Y*np.log(p/q)+(1-Y)*np.log((1-p)/(1-q)))
                moment=(I-pi)*H/(pi*(1-pi))-(p+q)/2
                results.append([orient(sign*np.stack([l*(N==1),moment,l]).sum(1)) if t==120 else orient(sign*np.stack([l*(N==1),moment,l])[:,:t].sum(1)) for t in (60,120)])
            for t,acc in zip((60,120),np.mean(results,0)):
                rec.append([w,x,t,*acc])
    save('graph_worlds','world graph degree same isolate twins rank swap_possible',gdata)
    save('label_worlds','world k value cap gap',swaps)
    save('passive_worlds','world x T singleton moment private',rec)
    save('graphs','graph degree same isolate twins rank swap_possible',[[g,*np.mean([r[2:] for r in gdata if r[1]==g],0)] for g in GRAPHS])
    save('labels','k mean lo hi cap gap',[[k,*interval(np.array([r[2] for r in swaps if r[1]==k])),*np.mean([r[3:] for r in swaps if r[1]==k],0)] for k in [0,3,6]])
    save('passive','x T view acc lo hi',[[x,t,m,*interval(np.array([r[j] for r in rec if r[1:3]==[x,t]]))] for x in (0.,.25) for t in (60,120) for j,m in enumerate(['singleton','moment','private'],3)])
if __name__=='__main__':analyze()
