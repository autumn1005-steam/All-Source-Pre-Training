from features import *
from concurrent.futures import ProcessPoolExecutor
EXTRA=['starter','first4','active10','fresh100','outflow','out_age','new_age','out1000',
       'two','resource','fast_two','cross_age','overlap','commonout','commonin',
       'flow','reverseflow','mutual_recent','lag_sum','lag_mix','lag_fast','lag_fresh',
       'lag_lift','co_count','co_norm','co_lift','co_recent','co_max','co_min','novel_seq',
       'lag23','lag23_recent','sender_depth','elapsed','width','prior_size','time_density']
def extend(n):
    tic=time.time()
    df=pd.read_csv('data/ml_'+n+'.csv',usecols=['u','i','ts'])
    q=pd.read_csv('cache/'+n+'.csv')
    t=df.ts.to_numpy();u=df.u.to_numpy(int);v=df.i.to_numpy(int)
    dest,vc=np.unique(v,return_inverse=True);M=len(dest);N=max(u.max(),v.max())+1
    L=len(t);idx=np.arange(L);st=np.searchsorted(t,t)
    assert np.array_equal(vc[q.row],q.pos)
    bip=not np.intersect1d(dest,u).size
    gp=df.groupby(['u','ts'],sort=False).i
    starter=df.groupby('u').cumcount().to_numpy()-gp.cumcount().to_numpy()
    first=(t==df.groupby(['u','i']).ts.transform('min').to_numpy())
    uniq=~df.duplicated(['u','i']).to_numpy()
    # All observed partners at the preceding distinct sender time. Do not serialize simultaneous events.
    code=gp.ngroup().to_numpy();sz=np.bincount(code);end=np.cumsum(sz);order=np.argsort(code,kind='stable')
    prev=gp.first().reset_index();prev['current']=np.arange(len(prev))
    lag=prev.groupby('u').current.shift(fill_value=-1).to_numpy()
    ww=np.r_[sz,0][lag[code]]
    rows=np.repeat(idx,ww)
    pos=np.arange(len(rows))-np.repeat(ww.cumsum()-ww,ww)
    prevcol=vc[order[(end-sz)[lag[code[rows]]]+pos]]
    stop=np.r_[0,ww.cumsum()]
    # Additional lags only if the corresponding past basket is unambiguous.
    unique=np.where(sz==1,vc[order[end-1]],-1)
    g2=np.where(lag>=0,lag[lag],-1);g3=np.where(g2>=0,lag[g2],-1)
    skip=[np.where(g>=0,unique[g],-1)[code] for g in [g2,g3]]
    # Build item co-adoption increments by earlier occurrence of the later first adoption.
    src=idx[uniq];temp=pd.DataFrame({'u':u[src],'row':src})
    deg=temp.groupby('u').cumcount().to_numpy();sourceorder=np.argsort(u[src],kind='stable')
    left=np.cumsum(np.r_[0,np.bincount(u[src],minlength=N)[:-1]])
    cut=np.r_[0,deg.cumsum()]; print(n,'crosses',len(rows),'pairs',int(cut[-1]),flush=True)
    # Directed flow buffers, never exposed before their timestamp is closed.
    def mat():return np.zeros((M,M),np.int32)
    flow=mat();newflow=mat();skipped=mat();flast=mat()-1;slast=mat()-1;co=mat()
    last=np.full((N,M),-1,np.int32)
    sent=np.zeros(N,int);emitted=np.full(N,-1,int);fresh=np.zeros(M,int);newage=np.full(M,-1,int)
    starts=np.zeros(M,int);early=starts.copy()
    if not bip:
        adj=np.zeros((N,N),np.int32);recent=np.full_like(adj,-1)
    z=np.lib.format.open_memmap('cache/'+n+'_plus.npy','w+',dtype='float32',shape=(len(q),M,len(EXTRA)))
    lo=0
    for j,row in enumerate(q.row.to_numpy()):
        r=st[row];s=u[row]
        if r>lo:
            i=idx[lo:r];a=u[i];c=vc[i];b=v[i];tm=st[i];y=first[i]
            np.maximum.at(last,(a,c),tm);np.maximum.at(emitted,a,tm);np.add.at(sent,a,1)
            np.add.at(fresh,c,y.astype(int));np.maximum.at(newage,c[y],tm[y])
            np.add.at(starts,c[starter[i]==0],1);np.add.at(early,c[starter[i]<4],1)
            sl=slice(stop[lo],stop[r]);tar=rows[sl];pair=prevcol[sl],vc[tar]
            np.add.at(flow,pair,1);np.add.at(newflow,pair,first[tar].astype(int));np.maximum.at(flast,pair,st[tar])
            for prior in skip:
                use=i[prior[i]>=0];ij=prior[use],vc[use]
                np.add.at(skipped,ij,1);np.maximum.at(slast,ij,st[use])
            if not bip:
                np.add.at(adj,(a,b),1);np.maximum.at(recent,(a,b),tm)
            il,ir=np.searchsorted(src,[lo,r])
            if cut[ir]!=cut[il]:
                cc=np.repeat(src[il:ir],deg[il:ir])
                offs=np.arange(cut[il],cut[ir])-np.repeat(cut[il:ir],deg[il:ir])
                aa=vc[cc];bb=vc[src[sourceorder[left[u[cc]]+offs]]]
                np.add.at(co,(aa,bb),1);np.add.at(co,(bb,aa),1)
            lo=r
        def age(x):return np.where(x<0,0.,10./np.log2(2+r-x))
        f=z[j]; f[:]=0
        l1=st[max(0,r-10)];l2=st[max(0,r-100)];l3=st[max(0,r-1000)]
        f[:,:8]=np.column_stack([np.log1p(starts),np.log1p(early),np.log1p(np.bincount(vc[l1:r],minlength=M)),np.log1p(np.bincount(vc[l2:r][first[l2:r]],minlength=M)),np.log1p(sent[dest]),age(emitted[dest]),age(newage),np.log1p(np.bincount(u[l3:r],minlength=N)[dest])])
        if not bip:
            prior=np.maximum(recent[s],recent[:,s]);w=np.flatnonzero(prior>=0);w=w[w!=s]
            if len(w):
                # Up to 48 most recent undirected intermediates plus ties at the boundary.
                if len(w)>48:w=w[prior[w]>=np.partition(prior[w],-48)[-48]]
                A=adj[w][:,dest].astype(float);B=adj[:,w][dest].T.astype(float)
                e=np.maximum(recent[w][:,dest],recent[:,w][dest].T)
                mask=e>=0
                delta=np.maximum(0,r-np.minimum(prior[w,None],e))
                rate=np.where(mask,1./(1+delta/250.),0)
                degw=sent[w]+1
                f[:,8:18]=np.column_stack([np.log1p(mask.sum(0)),np.log1p(100*(mask/degw[:,None]).sum(0)),np.log1p(10*rate.sum(0)),age(np.minimum(prior[w,None],e).max(0)),np.log1p(np.minimum((adj[s,w]+adj[w,s])[:,None],A+B).sum(0)),np.log1p(((adj[s,w,None]>0)&(B>0)).sum(0)),np.log1p(((adj[w,s,None]>0)&(A>0)).sum(0)),np.log1p(((adj[s,w,None]>0)&(A>0)).sum(0)),np.log1p(((adj[w,s,None]>0)&(B>0)).sum(0)),np.log1p((mask&(np.abs(prior[w,None]-e)<100)).sum(0))])
        past=last[s];h=np.flatnonzero(past>=0)
        if len(h):
            if len(h)>16:h=h[past[h]>=np.partition(past[h],-16)[-16]]
            w=past[h];cur=h[w==w.max()];decay=1./(1+(w.max()-w)/1000)
            sim=co[h];den=np.maximum(fresh[h],1)[:,None];joint=sim/np.sqrt(den*np.maximum(fresh,1)[None,:])
            path=flow[cur].sum(0);a=flow[h]
            f[:,18:32]=np.column_stack([np.log1p(path),np.log1p((a*decay[:,None]).sum(0)),age(flast[h].max(0)),age(flast[cur].max(0)),np.log1p(100*path/(fresh+1)),np.log1p(sim.sum(0)),np.log1p(10*joint.sum(0)),np.log1p(1000*(sim/den).mean(0)/(fresh+1)),np.log1p(10*(joint*decay[:,None]).sum(0)),np.log1p(10*joint.max(0)),np.log1p(10*joint.min(0)),np.log1p(newflow[cur].sum(0)),np.log1p(skipped[cur].sum(0)),age(slast[cur].max(0))])
        f[:,32:]=[np.log1p(sent[s]),age(emitted[s]),np.log1p(len(h)),np.log1p((fresh>0).sum()),np.log1p(t[row]-t[l2])]
    z.flush()
    print('finished',n,round(time.time()-tic,2),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:list(ex.map(extend,sys.argv[1:] or NAMES))
