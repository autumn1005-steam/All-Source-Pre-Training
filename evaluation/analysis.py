"""Evaluate three-way paired hits and replay protected decisions at each budget."""
from pathlib import Path
import numpy as np, pandas as pd
path=Path(__file__).resolve().parent
r=path.parent
import shutil
if not (path/"selection.csv").exists():shutil.copyfile(r/"selection.csv",path/"selection.csv")
seeds=[0,1,2,3,42]
names=['uci','enron','mooc','wikipedia','reddit','lastfm','Contacts']
tags=['Ridge','combinedLocal32','combinedLocal128','Positive','PositiveNull','GuardLocal','Protected','Plain']
if not (path/'inputs.npz').exists():
    x={}
    for n in names:
        d=dict(np.load(r/f'baseline/{n}.npz'))
        for t in ['paired','select','guard']:
            with np.load(r/f'ranks/{n}_{t}.npz') as z:
                d.update(dict(zip(z['names'],z['rank'].T)))
        q=pd.read_csv(r/f'baseline/meta_{n}.csv')
        x[n+'_meta']=np.stack([np.unique(q.ts.to_numpy(),return_inverse=True)[1],q.slot,q.cold,q.sender_out,q.receiver_in,q.split=='test',q.catalog,q['unique'],d['Starter']],1).astype('int32')
        x[n+'_ranks']=np.stack([np.stack([d[k+'_'+str(s)] for k in tags],1) for s in seeds],1).astype('int32')
    np.savez_compressed(path/'inputs.npz',**x)
data=np.load(path/'inputs.npz')
agree=[];replay=[];stats=[];cohort=[];profile=[]
for n in names:
    t,slot,cold,sender,rec,te,catalog,distinct,start=data[n+'_meta'].T
    ranks=data[n+'_ranks']
    te=te.astype(bool); cold=cold.astype(bool)
    assert np.all(np.diff(t)>=0) and t[te].min()>t[~te].max()
    stats.append([n,te.sum(),len(np.unique(t[te])),*np.percentile(catalog[te],[25,50,75,100]),cold[te].sum(),(sender[te]==0).sum(),(rec[te]<=4).sum()])
    for j,s in enumerate(seeds):
        simple,local,match,full,shuffle,ref,protected,plain=ranks[:,j].T
        for k in range(1,11):
            a,b,c=[z[te]<=k for z in [full,match,shuffle]]
            w=(a&~b&~c).sum();l=(~a&b&c).sum()
            v=(a&(b^c)).sum();u=(~a&(b^c)).sum()
            np.testing.assert_equal(2*(w-l)+v-u,2*a.sum()-b.sum()-c.sum())
            agree.append([n,s,k,te.sum(),w,l,v,u,100*(w-l)/te.sum(),50*(v-u)/te.sum(),100*(a.mean()-b.mean()),100*(a.mean()-c.mean())])
        for h,mask in [('cold',cold),('short',(sender>=1)&(sender<=4)),('rare',rec<=4),('zero',sender==0),('warm',sender>=5),('distinct',distinct==1),('all',te)]:
            f=te&mask
            cohort.append([n,s,h,f.sum(),*[(z[f]<=10).sum() for z in [plain,local,match,shuffle,full]]])
        at=np.searchsorted(t,t)
        def specialist(z):
            gain=((start<=10).astype(int)-(z<=10))*cold
            return np.where(cold&(np.r_[0,gain.cumsum()][at]>0),start,z)
        trial=np.stack([simple,specialist(local),specialist(full)],1)
        ishit=(trial<=10).astype(int)
        for budget in [0,1,2,5,10,25,None]:
            pred=np.zeros(len(t),int); use=np.zeros(len(t),bool)
            for g in [0,1,2]:
                ix=np.where(np.digitize(sender,[1,5])==g)[0]
                if not len(ix):continue
                rows,blocks=np.unique(t[ix],return_inverse=True)
                hits=np.stack([np.bincount(blocks,weights=z) for z in ishit[ix].T],1).astype(int)
                past=hits.cumsum(0)-hits
                base=(past[:,1]>past[:,0]).astype(int)[blocks]
                active=(past[:,2]>past[:,:2].max(1))[blocks]&te[ix]
                b=trial[ix,base]
                assert np.array_equal(b,ref[ix])
                diff=(ishit[ix,2]-ishit[ix,base])*active
                net=np.zeros(len(rows),int)
                if budget is None:
                    allow=active
                else:
                    balance=budget
                    for h in np.unique(blocks[diff!=0]):
                        lo,hi=np.searchsorted(blocks,[h,h+1])
                        net[h]=diff[lo:hi][slot[ix[lo:hi]]<=balance].sum()
                        balance+=net[h]
                        assert balance>=0
                    allow=active&(slot[ix]<=(budget+net.cumsum()-net)[blocks])
                use[ix]=allow
                pred[ix]=np.where(allow,trial[ix,2],b)
                bytime=np.bincount(blocks,weights=diff*allow)
                if budget is not None:assert np.array_equal(net,bytime)
                profile.append([n,s,g,'free' if budget is None else str(budget),int(allow.sum()),int(active.sum()),int(min(0,bytime.cumsum().min())),int(bytime.sum())])
            if budget==5:assert np.array_equal(pred,protected)
            if budget==0:assert np.array_equal(pred,ref)
            replay.append([n,s,'free' if budget is None else str(budget),int(te.sum()),int(use.sum()),100*np.mean(pred[te]<=10),np.mean((pred[te]<=10)/pred[te]),100*np.mean(full[te]<=10),100*np.mean(ref[te]<=10)])
def save(rows,cols,file):
    df=pd.DataFrame(rows,columns=cols.split())
    df.to_csv(path/(file+'.csv'),index=False)
    return df
a=save(agree,'network seed k n W L U V consensus split vsLocal vsShuffled','joint')
b=save(replay,'network seed budget n used H RR static reference','replay')
c=save(cohort,'network seed cohort n paths local32 local128 shuffled calibrated','cohort')
p=save(profile,'network seed group budget used eligible minimum net','accounts')
print(save(stats,'network n times q25 median q75 max cold zero rare','catalog').to_string(index=False))
print(a.groupby('k').mean(numeric_only=True).iloc[[0,2,4,9],-4:].round(4))
print(a[a.k==10].groupby('network').mean(numeric_only=True).iloc[:,3:].round(3))
print(a[a.k==10][['W','L','U','V']].sum()/5)
print(b.groupby('budget')[['used','H','RR']].mean().round(5),b.groupby('budget').used.sum()/5)
print(p.groupby('budget').minimum.min(),p.groupby('budget').eligible.sum()/5)
w=c.groupby('cohort').sum(numeric_only=True)
print((100*w.iloc[:,2:].div(w.n,axis=0)).round(3),w.n/5)
print(b[b.budget=='5'].groupby('network')[['used','H','static','reference']].mean().round(4))
