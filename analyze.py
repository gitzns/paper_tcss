"""World-level paired summaries, no input other than simulation outputs."""
from teams import *
from probes import save,interval
from scipy.stats import t

def load(block):
    z=np.load(ROOT/(block+'.npz'))
    keys=[tuple(json.loads(k)) for k in z['keys']]
    return z,keys,z['values']
def run():
    lock=json.loads((ROOT/'lock.json').read_text())
    for block in ['dev','cal','missing','test']:
        z,K,V=load(block)
        assert list(z['metrics'])==FIELDS and len(set(K))==len(K) and np.isfinite(V).all()
        save(block+'_means','graph view path rule parameter fallback rho '+' '.join(FIELDS)+' value_se',
             [[*key,*v.mean(0),v[:,0].std(ddof=1)/np.sqrt(len(v))] for key,v in zip(K,V.transpose(1,0,2))])
        if block=='dev':
            dev=[]
            for r,grid in GRID.items():
                out={h:V[:,[k[3:5]==(r,h) for k in K],0].mean() for h in grid}
                assert max(out,key=out.get)==lock[r]
                dev.extend([r,h,y,int(h==lock[r])] for h,y in out.items())
            save('tuning','rule parameter value chosen',dev)
        if block=='cal':
            target=V[:,[k[3]=='scaled' for k in K],11].mean()
            errs={h:V[:,[k[3:5]==('hard',h) for k in K],11].mean() for h in np.arange(1.5,6.1,.5)}
            assert min(errs,key=lambda h:abs(target-errs[h]))==lock['hard']
            save('calibration','threshold stable target chosen',[[h,val,target,int(h==lock['hard'])] for h,val in errs.items()])
    dat=dict(zip(K,V.transpose(1,0,2)))
    def y(g,v,p='F',r='scaled',h=None):
        return dat[('full' if v=='P' else g),v,p,r,lock[r] if h is None else h,-1,1.]
    def paired(x,num=1):
        e=x.std(ddof=1)*t.ppf(1-.025/num,len(x)-1)/np.sqrt(len(x))
        m=x.mean()
        return [100*m,100*(m-e),100*(m+e)]
    main=[];sens=[];alg=[];control=[];traj=[]
    for g in GRAPHS:
        a=y(g,'T')
        assert np.allclose(a[:,0]+a[:,4:7].sum(1),.85)
        for name,b in [('pooled',y(g,'A')),('private',y(g,'P')),('fixed',y(g,'T','F','fixed'))]:
            main.append([g,name,*paired(a[:,0]-b[:,0],15)])
        for v in 'ATOMP':
            b=y(g,v)
            control.append([g,v,*b.mean(0),*paired(a[:,0]-b[:,0])])
        for h in GRID['fixed']:
            def diff(v,p):return y(g,v,p)[:,0]-y(g,v,p,'fixed',h)[:,0]
            interaction=diff('T','F')-diff('A','F')-diff('T','S')+diff('A','S')
            sens.append([g,h,*paired(diff('T','F')),*paired(interaction)])
        for r,h in [(r,lock[r]) for r in RULES]+[('fixed',12),('fixed',24)]:
            s=y(g,'T','S',r,h);f=y(g,'T','F',r,h)
            vals=[y(g,'T',p,r,h)[:,0].mean() for p in PATHS]
            alg.append([g,r,h,*vals, np.mean(vals),s[:,11].mean(),s[:,10].mean(),*f.mean(0),60*(.85-f[:,0].mean()),y(g,'T','R',r,h)[:,7].mean(),*paired(f[:,0]-a[:,0])])
        for p in PATHS:
            for r in ['scaled','raw','fixed','bayes','hard']:
                vv=y(g,'T',p,r)
                traj.append([g,p,r,*paired(vv[:,0]-y(g,'T',p,'fixed')[:,0]),*paired(vv[:,0]-y(g,'T',p)[:,0]),*paired(vv[:,0]-y(g,'A',p,r)[:,0])])
    save('primary','graph comparator delta lo hi',main)
    save('sensitivity','graph h direct lo hi interaction loJ hiJ',sens)
    save('controls','graph view '+' '.join(FIELDS)+' delta lo hi',control)
    save('algorithms','graph rule parameter '+' '.join(PATHS)+' nine_mean stable_strong stable_retention '+' '.join(FIELDS)+' loss60 return61 delta lo hi',alg)
    save('paired','graph path rule vs_fixed loF hiF vs_scaled loS hiS vs_pool loA hiA',traj)
    assert np.allclose(y('full','A')[:,0],.625) == False # sampling variation from actual choices
    assert np.allclose(y('full','A')[:,5],.2025)
    assert np.allclose(y('full','A','U')[:,5],.1575)
    assert np.allclose(z['paths'][:,:60,0].mean(1),V[:,:,0].mean(0))
    print('Checked all blocks and 15 primary contrasts.')
if __name__=='__main__':run()
