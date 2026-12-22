from analysis import *
random=np.random.default_rng(221)
draw=[];estimate=[]
for n in names:
    t,slot,cold,sender,rec,te,catalog,distinct,start=data[n+'_meta'].T
    te=te.astype(bool)
    tid=np.unique(t[te],return_inverse=True)[1]
    block=tid*32//(tid.max()+1)
    select=random.integers(0,32,(5000,32))
    size=np.bincount(block,minlength=32)
    R=data[n+'_ranks'][te]
    cols=[]
    for k in (1,3,5,10):
        f,l,h=(R[:,:,i]<=k for i in (3,2,4))
        A=(f&~l&~h).astype(float)-(~f&l&h)
        D=(f.astype(float)-.5)*(l^h)
        cols.extend([A.mean(1),D.mean(1),(A+D).mean(1)])
    total=np.stack([np.bincount(block,weights=col,minlength=32) for col in cols],1)
    draw.append(total[select].sum(1)/size[select].sum(1)[:,None])
    estimate.append(total.sum(0)/size.sum())
arr=100*np.array(estimate)
lo=(arr.sum(0)-arr)/6
report=pd.DataFrame({'cutoff':np.repeat([1,3,5,10],3),'component':['agree','disagree','combined']*4,'estimate':arr.mean(0),'low':np.quantile(np.mean(draw,axis=0)*100,.025,axis=0),'high':np.quantile(np.mean(draw,axis=0)*100,.975,axis=0),'min_loo':lo.min(0),'max_loo':lo.max(0)})
report.to_csv(path/'intervals.csv',index=False)
print(report.round(4).to_string(index=False))
selection=pd.read_csv(path/'selection.csv')
c=selection.method.str.replace('Null','').map({'Positive':.5,'Select':0,'Sparse':-.5})
predict=selection[['local_gain1','local_gain2']].max(axis=1)<=-2*c
actual=(selection[['weight1','weight2']]==0).all(axis=1)
assert np.array_equal(predict,actual)
print('Rejection tests',len(actual),'max residual',selection.kkt.max())
print(pd.read_csv(path/'cohort.csv').query("cohort=='cold'").groupby('network').mean(numeric_only=True).round(1))
