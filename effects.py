from audit import *
def compare():
    pairs=[('mixture128', 'Plain'), ('mixture128', 'combinedLocal32'), ('mixture128', 'combinedLocal128'), ('mixture128', 'JointNull'), ('mixture128', 'Receiver'), ('mixture128', 'combinedTrust128'), ('mixture128', 'Only32e48'), ('mixture128', 'Pre32e6'), ('Joint', 'JointNull'), ('combinedTrust128', 'combinedLocal128'), ('combinedTrust128', 'Plain'), ('Pre32e6', 'Only32e6'), ('Pre32e48', 'Only32e48'), ('Pre512', 'Only512'), ('Pre3840', 'Only3840'), ('Guard', 'GuardLocal'), ('Guard', 'GuardNull'), ('Guard', 'mixture128'), ('GuardSolo', 'GuardLocal'), ('Positive', 'Plain'), ('Positive', 'combinedLocal32'), ('Positive', 'combinedLocal128'), ('Positive', 'PositiveNull'), ('Positive', 'mixture128'), ('Positive', 'combinedTrust128'), ('Positive', 'Pre32e6'), ('Positive', 'Only32e6'), ('Positive', 'Select'), ('Positive', 'Sparse'), ('Protected', 'GuardLocal'), ('Protected', 'ProtectedNull'), ('Protected', 'Positive'), ('Select', 'SelectNull'), ('Sparse', 'SparseNull')]
    rng=np.random.default_rng(221);boot=[];data=[]
    for n in NAMES:
        q,d=read(n);test=(q.split=='test').to_numpy()
        time=q.ts[test].to_numpy();ts=np.unique(time);block=np.searchsorted(ts,time)*32//len(ts)
        sel=rng.integers(0,32,(5000,32));size=np.bincount(block,minlength=32)
        measure=[];scores={k:np.stack([d[k+'_'+str(s)][test] for s in SEEDS],1) for k in set(x for z in pairs for x in z)}
        for a,b in pairs:
            for metric in ['H10','RR10']:
                val=lambda r: (r<=10)/(r if metric=='RR10' else 1.)
                delta=val(scores[a])-val(scores[b]);measure.append(delta.mean(1))
                for j,s in enumerate(SEEDS):
                    value=delta[:,j]
                    data.append((n,a,b,metric,s,len(value),value.mean(),sum(value>0),sum(value<0)))
        total=np.stack([np.bincount(block,weights=v,minlength=32) for v in measure],1)
        boot.append(total[sel].sum(1)/size[sel].sum(1)[:,None])
    p=pd.DataFrame(data,columns='domain method control metric seed count delta win loss'.split());p.to_csv('paired.csv',index=False)
    b=np.mean(boot,axis=0);out=[]
    for i,(m,c) in enumerate(pairs):
        for j,k in enumerate(['H10','RR10']):
            a=p[(p.method==m)&(p.control==c)&(p.metric==k)];d=a.groupby('domain').delta.mean()
            loo=(d.sum()-d)/6;means=a.groupby('seed').delta.mean()
            out.append((m,c,k,(d>0).sum(),(a.delta>0).sum(),d.mean(),*np.quantile(b[:,i*2+j],[.025,.975]),loo.min(),loo.max(),means.min(),means.max(),a.win.sum()/5,a.loss.sum()/5))
    z=pd.DataFrame(out,columns='method control metric graphs runs macro low high loo_min loo_max seed_min seed_max found lost'.split());z.to_csv('effects.csv',index=False)
    print(z.query("metric=='H10'").round(5).to_string(index=False))
if __name__=='__main__':compare()
