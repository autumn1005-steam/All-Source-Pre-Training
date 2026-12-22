from walk import *
# Simultaneous batches are atomic. Look up recent chronological sender baskets, exact meetings, and short sequences.
def contexts(n):
    tic=time.time();q,d,ix,u,v,t,dest,vc=source(n);N=max(u.max(),v.max())+1;M=len(dest);st=np.searchsorted(t,t)
    stamp,slot=np.unique(t,return_inverse=True);bip=len(np.intersect1d(u,dest))==0
    x=np.lib.format.open_memmap('temp/'+n+'_basket.npy','w+',dtype='float32',shape=(len(ix),M,24))
    rows=np.arange(len(t));g=d.groupby(['u','ts'],sort=False);group=g.ngroup().to_numpy()
    a=d.assign(g=group).drop_duplicates(['u','i','ts']);sel=a.index.to_numpy()
    sz=np.bincount(group[sel]);stop=sz.cumsum();order=sel[np.argsort(group[sel],kind='stable')]
    lo=0;last=np.full((N,M),-1,np.int32);A=np.zeros((N,M),np.int32)
    total=np.zeros(M,int);cnt=np.zeros(M,int);batchcnt=np.zeros(M,int);response=np.zeros(M,int)
    meeting=np.zeros((M,M),np.int32);shared=np.zeros_like(meeting)-1
    # For every past group, count co-receivers exactly once, even in duplicated mail logs.
    begin=np.flatnonzero(sz>1)
    if not bip:adj=np.full((N,N),-1,np.int32);peer=np.zeros((N,N),np.int32)
    sender_order=np.argsort(u,kind='stable');off=np.cumsum(np.r_[0,np.bincount(u,minlength=N)])
    keys=g.i.nunique().to_numpy();partner=g.i.first().to_numpy();keydest=np.where(keys==1,np.searchsorted(dest,partner),-1)
    gs=g.u.first().to_numpy();gsidx=np.argsort(gs,kind='stable')
    goff=np.cumsum(np.r_[0,np.bincount(gs,minlength=N)])
    dt=t[order[stop-sz]]
    # Transition maps indexed by the last two distinct sender times and the elapsed gap bin.
    index=np.arange(len(gs));pos=np.empty_like(gsidx);pos[gsidx]=index
    h1=gsidx[(pos-1).clip(0)];h2=gsidx[(pos-2).clip(0)]
    src=np.where((pos-goff[gs])>=1,keydest[h1],-1)
    src2=np.where((pos-goff[gs])>=2,keydest[h2],-1)
    gapbin=np.digitize(dt-dt[h1],[10,120,1800,86400])
    good=src[group[sel]]>=0;pre=src[group[sel]];nextv=vc[sel]
    # Historical transitions stored under inverted keys, use strict prefix at lookup.
    def index_by(key,use):
        a=np.flatnonzero(use);b=a[np.argsort(key[a],kind='stable')]
        val=key[b].astype('int64')*(len(t)+1)+sel[b]
        return val
    seqkey=src2[group[sel]]*M+pre
    a2=index_by(seqkey,good&(src2[group[sel]]>=0))
    a1=index_by(pre,good)
    def lookup(key,arr,r):
        base=int(key)*(len(t)+1);p1,p2=np.searchsorted(arr,[base,base+r])
        return arr[max(p1,p2-4000):p2]%(len(t)+1)
    # co-time tables updated vectorially for active sender baskets
    size=sz[begin];reps=size**2;ends=np.r_[0,reps.cumsum()]
    birth=order[stop[begin]-size]
    assert np.all(np.diff(birth)>=0)
    prev=np.full(N,-1,int);lastcontact=np.full(N,-1,int)
    for j,i in enumerate(ix):
        s=u[i];r=st[i];tick=slot[i]
        if r>lo:
            l,h=np.searchsorted(sel,[lo,r]);I=sel[l:h];a=u[I];b=vc[I];c=v[I];sl=slot[I]
            np.add.at(total,b,1);np.add.at(cnt,b,(sz[group[I]]==1).astype(int))
            np.add.at(batchcnt,b,(sz[group[I]]>=4).astype(int));np.maximum.at(prev,a,sl)
            np.maximum.at(last,(a,b),sl);np.add.at(A,(a,b),1)
            np.maximum.at(lastcontact,a,sl);np.maximum.at(lastcontact,c,sl)
            if not bip:
                np.maximum.at(adj,(a,c),sl);np.maximum.at(adj,(c,a),sl)
                np.add.at(peer,(a,c),1);np.add.at(peer,(c,a),1)
            il,ir=np.searchsorted(birth,[lo,r])
            if ir>il:
                pick=np.repeat(np.arange(il,ir),reps[il:ir])
                part=np.arange(ends[il],ends[ir])-ends[pick]
                ns=size[pick];p=stop[begin[pick]]-ns
                left=vc[order[p+part//ns]];right=vc[order[p+part%ns]]
                np.add.at(meeting,(left,right),1);np.maximum.at(shared,(left,right),slot[birth[pick]])
            lo=r
        f=x[j];f[:]=0
        def rec(y):return np.where(y>=0,10/np.log2(2+tick-y),0)
        active=lastcontact[dest]
        f[:,:6]=np.column_stack([np.log1p(total),np.log1p(cnt),np.log1p(batchcnt),np.log1p(10*batchcnt/(total+1)),rec(active),np.log1p(100/(1+np.maximum(0,tick-active)))])
        if not bip:
            prior=adj[s];w=np.flatnonzero(prior>=0);w=w[w!=s]
            if len(w):
                if len(w)>48:w=w[prior[w]>=np.partition(prior[w],-48)[-48]]
                t1=prior[w,None];t2=adj[w][:,dest]
                reach=(t2>=0);co=(t1==t2)&reach
                lag=tick-np.minimum(t1,t2)
                path=np.where(reach,1/(1+lag),0.)
                mass=np.maximum(1,peer[w].sum(1))[:,None]
                f[:,6:15]=np.column_stack([np.log1p(co.sum(0)),np.log1p(((lag<=1)&reach).sum(0)),np.log1p(((lag<=4)&reach).sum(0)),rec(np.where(reach,np.minimum(t1,t2),-1).max(0)),np.log1p(10*path.sum(0)),np.log1p((1000*path/mass).sum(0)),np.log1p(10*(path*co).sum(0)),np.log1p(10*np.where(reach,1./(1+tick-t2),0.).sum(0)),np.log1p(np.where(reach,peer[s,w,None]*peer[w][:,dest]*path,0).sum(0))])
        seen=np.flatnonzero(last[s]>=0)
        if len(seen):
            if len(seen)>16:seen=seen[last[s,seen]>=np.partition(last[s,seen],-16)[-16]]
            b=seen[last[s,seen]==last[s,seen].max()]
            f[:,15:19]=np.column_stack([np.log1p(meeting[b].sum(0)),np.log1p(meeting[seen].sum(0)),rec(shared[b].max(0)),rec(shared[seen].max(0))])
            hist=gsidx[goff[s]:goff[s+1]];start=np.searchsorted(dt[hist],t[i]);hist=hist[:start]
            if start and keydest[hist[-1]]>=0:
                p=keydest[hist[-1]];events=lookup(p,a1,r)
                gb=np.digitize(t[i]-dt[hist[-1]],[10,120,1800,86400])
                sub=events[gapbin[group[events]]==gb]
                recent=events[-64:]
                f[:,19]=np.log1p(np.bincount(vc[sub],minlength=M))
                f[:,20]=np.log1p(np.bincount(vc[recent],minlength=M))
                f[:,21]=np.log1p(np.bincount(vc[events],weights=1/(1+(r-st[events])/1000),minlength=M)*10)
                if start>=2 and keydest[hist[-2]]>=0:
                    sub=lookup(keydest[hist[-2]]*M+p,a2,r)
                    f[:,22]=np.log1p(np.bincount(vc[sub],minlength=M))
                    f[:,23]=np.log1p(np.bincount(vc[sub],weights=1/(1+(r-st[sub])/5000),minlength=M)*10)
    x.flush();print(n,round(time.time()-tic,1),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:list(pool.map(contexts,sys.argv[1:] or NAMES))
