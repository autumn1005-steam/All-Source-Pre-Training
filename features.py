import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import pandas as pd,numpy as np,json,hashlib,sys,time
from pathlib import Path
NAMES=['uci','enron','mooc','wikipedia','reddit','lastfm','Contacts']
SEEDS=[0,1,2,3,42]
FEAT=['volume','adoptions','last1000','last100','new1000','freshness','youth','fraction','reverse','reverse_age','transition','transition_share','last_transition','transition_adopt','two_step','common','later']
P=8
def prepare(n):
    p=Path('data/ml_'+n+'.csv')
    assert hashlib.sha256(p.read_bytes()).hexdigest()==json.loads(Path('rolling/'+n+'.json').read_text())['hash']
    d=pd.read_csv(p,usecols=['u','i','ts'])
    t=d.ts.to_numpy();u=d.u.to_numpy(int);v=d.i.to_numpy(int); L=len(t)
    assert np.all(t[1:]>=t[:-1])
    # Collapse by (sender,time) for the lagged context. Use a unique last recipient only.
    g=d.groupby(['u','ts'],sort=False).i
    z=g.first();z[g.nunique()>1]=-1
    lag=z.groupby(level=0,sort=False).shift(fill_value=-1).to_numpy()[g.ngroup().to_numpy()]
    first=(t==d.groupby(['u','i']).ts.transform('min').to_numpy())
    ok=t>d.groupby('i').ts.transform('min').to_numpy()
    out=d.groupby('u').cumcount().to_numpy()
    start=np.searchsorted(t,t)
    out=out-g.cumcount().to_numpy()
    received=d.groupby('i').cumcount().to_numpy()
    received=received-d.groupby(['i','ts']).cumcount().to_numpy()
    test=t>=t[int(.85*L)]; tr=(t>=t[int(.20*L)])&(t<t[int(.70*L)])
    val=(~test)&(t>=t[int(.70*L)])
    dest,vc=np.unique(v,return_inverse=True); M=len(dest); N=max(u.max(),v.max())+1
    dmap=np.full(N,-1);dmap[dest]=np.arange(M)
    dc=dmap[u];lc=np.where(lag<0,-1,dmap[lag])
    # Strict past features do not use a future ordering within the current timestamp.
    infirst=np.full(N,L);np.minimum.at(infirst,v,np.arange(L))
    base=first&(u!=v)
    meta=pd.DataFrame(dict(row=np.arange(L),ts=t,first=first,available=ok,sender_out=out,receiver_in=received,cold=(out==0)&(start<=infirst[u]),split=np.where(test,'test',np.where(val,'val','fit'))))
    meta.loc[test&(u!=v)].to_csv('cache/'+n+'_scope.csv.gz',index=False)
    rng=np.random.default_rng(919)
    def sub(mask,k):
        a=np.flatnonzero(mask&base&ok);return rng.choice(a,min(k,len(a)),replace=False)
    ix=np.sort(np.r_[sub(tr,4096),sub(val,512),np.flatnonzero(test&base&ok)])
    print(n,M,len(ix),np.sum(test&base&ok),np.sum(test&base&~ok),flush=True)
    # Incrementally update all counts for a closed prefix at once.
    a=np.zeros((N,M),np.int32);last=np.full_like(a,-1)
    trans=np.zeros((M,M),np.int32);adopt=trans.copy();prev=np.full_like(trans,-1)
    inc=np.zeros(M,int);fresh=inc.copy();r100=inc.copy();r1k=inc.copy();f1k=inc.copy()
    end=np.full(M,-1);born=np.full(M,L)
    h=np.lib.format.open_memmap('cache/'+n+'.npy','w+',dtype='float32',shape=(len(ix),M,len(FEAT)))
    lo=0; rows=np.arange(L);masks=np.zeros((len(ix),M),bool)
    for j,i in enumerate(ix):
        r=start[i];s=u[i];b=lc[i]
        if r>lo:
            k=rows[lo:r];c=vc[k];sender=u[k];f=first[k];tm=start[k]
            np.add.at(a,(sender,c),1);np.maximum.at(last,(sender,c),tm)
            np.add.at(inc,c,1);np.add.at(fresh,c,f.astype(int))
            np.minimum.at(born,c,tm);np.maximum.at(end,c,tm)
            for width,y,yn in ((100,r100,None),(1000,r1k,f1k)):
                # Include whole timestamp containing the W-th most recent event.
                left=start[max(0,lo-width)];right=start[max(0,r-width)]
                np.add.at(y,c,1);np.add.at(y,vc[left:right],-1)
                if yn is not None:
                    np.add.at(yn,c,f.astype(int));np.add.at(yn,vc[left:right],-first[left:right].astype(int))
            sel=lc[k]>=0; pair=(lc[k][sel],c[sel])
            np.add.at(trans,pair,1);np.add.at(adopt,pair,f[sel].astype(int));np.maximum.at(prev,pair,tm[sel])
            lo=r
        mask=(inc>0)&(dest!=s)&(a[s]==0)
        assert mask[vc[i]] and inc[vc[i]]==received[i] and a[s].sum()==out[i]
        masks[j]=mask
        x=h[j];x[:]=0
        x[:,:5]=np.log1p(np.stack([inc,fresh,r1k,r100,f1k],axis=1))
        def recent(last):return np.where(last>=0,1/np.log2(2+r-last),0.)
        x[:,5]=recent(end);x[:,6]=recent(np.where(born==L,-1,born))
        x[:,7]=fresh/np.maximum(inc,1)
        if dc[i]>=0:
            x[:,8]=np.log1p(a[dest,dc[i]]);x[:,9]=recent(last[dest,dc[i]])
        if b>=0:
            x[:,10]=np.log1p(trans[b]);x[:,11]=trans[b]/(inc+1)
            x[:,12]=recent(prev[b]);x[:,13]=np.log1p(adopt[b])
            x[:,14]=np.log1p(a[dest[b]])
            x[:,15]=np.log1p(a[dest,b])
            x[:,16]=np.log1p(np.maximum(0,end-last[s,b]))
    h.flush()
    info=meta.iloc[ix].copy();info['catalog']=masks.sum(1);info['pos']=vc[ix];info['lagged']=lc[ix]>=0
    info.to_csv('cache/'+n+'.csv',index=False)
    np.savez_compressed('cache/'+n+'.npz',ok=masks)
    print('done',n,info.split.value_counts().to_dict(),flush=True)
if __name__=='__main__':
    Path('cache').mkdir(exist_ok=True)
    for n in sys.argv[1:] or NAMES:prepare(n)
