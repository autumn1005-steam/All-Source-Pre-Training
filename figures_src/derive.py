"""Rebuild all measurements from paired ranks and fitted view coefficients."""
from pathlib import Path
import numpy as np, pandas as pd
base=Path(__file__).resolve().parent
data=base/'data'
data.mkdir(exist_ok=True)
root=base.parent
nets=['uci','enron','mooc','wikipedia','reddit','lastfm','Contacts']
seeds=[0,1,2,3,42]
if not (data/'paired.npz').exists():
    cache={}
    for name in nets:
        q=pd.read_csv(root/f'baseline/meta_{name}.csv')
        test=(q.split=='test').to_numpy()
        d=dict(np.load(root/f'baseline/{name}.npz'))
        with np.load(root/f'ranks/{name}_select.npz') as z:
            d.update(dict(zip(z['names'],z['rank'].T)))
        cache[name+'_time']=np.unique(q.ts[test].to_numpy(),return_inverse=True)[1].astype('int32')
        for m in ['Positive','Plain']:
            cache[name+'_'+m]=np.stack([d[m+'_'+str(s)][test] for s in seeds],1)
    np.savez_compressed(data/'paired.npz',**cache)
    a=pd.read_csv(root/'selection.csv').query("method=='Positive'")[['domain','seed','weight1','weight2']]
    a.to_csv(data/'weights.csv',index=False)
    pd.read_csv(root/'effects.csv').query("method=='Positive' and control=='Plain' and metric=='H10'").to_csv(data/'reference.csv',index=False)

cache=np.load(data/'paired.npz')
rng=np.random.default_rng(221)
matrix=np.zeros((5,5),int)
boot=[]; rows=[]; curves=[]
for name in nets:
    time=cache[name+'_time']
    block=time*32//(int(time.max())+1)
    sel=rng.integers(0,32,(5000,32))
    size=np.bincount(block,minlength=32)
    pos,plain=[cache[name+'_'+k] for k in ['Positive','Plain']]
    assert pos.shape==plain.shape==(len(time),5) and min(pos.min(),plain.min())>=1
    cuts=[2,4,6,11]
    np.add.at(matrix,(np.digitize(plain.ravel(),cuts),np.digitize(pos.ravel(),cuts)),1)
    for k in range(1,11):
        delta=(pos<=k).astype(float)-(plain<=k)
        curves.append([name,k,(delta>0).sum()/5,(delta<0).sum()/5,delta.mean()*100])
    total=np.bincount(block,weights=delta.mean(1),minlength=32)
    draw=100*total[sel].sum(1)/size[sel].sum(1)
    boot.append(draw)
    rows.append([name,len(time),100*delta.mean(),*np.quantile(draw,[.025,.975])])
rows.append(['Macro',sum(x[1] for x in rows),np.mean([x[2] for x in rows]),*np.quantile(np.mean(boot,axis=0),[.025,.975])])
df=pd.DataFrame(rows,columns='domain n gain low high'.split())
print(df.round(3))
ref=pd.read_csv(data/'reference.csv').iloc[0]
np.testing.assert_allclose(df.iloc[-1,2:].to_numpy(float),ref[['macro','low','high']].to_numpy(float)*100,atol=1.e-8)
matrix=matrix/len(seeds)
np.testing.assert_allclose(matrix.sum(),df.n.iloc[-1])
print(matrix.sum(),matrix.trace(),np.tril(matrix,-1).sum(),np.triu(matrix,1).sum())
bins=['1','2-3','4-5','6-10','>10']
df.to_csv(data/'effects.csv',index=False)
pd.DataFrame(matrix,index=bins,columns=bins).to_csv(data/'transitions.csv',index_label='Paths_to_Calibrated')
pd.DataFrame(curves,columns='domain k entries exits delta_pp'.split()).to_csv(data/'cutoffs.csv',index=False)
