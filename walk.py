from features import *
import scipy.sparse as sp
from concurrent.futures import ProcessPoolExecutor
ROOT=Path('.')
def source(n):
    q=pd.read_csv(ROOT/'cache'/(n+'.csv'))
    d=pd.read_csv(ROOT/'data'/('ml_'+n+'.csv'),usecols=['u','i','ts'])
    i=q.row.to_numpy();u=d.u.to_numpy(int);v=d.i.to_numpy(int);t=d.ts.to_numpy()
    dest,vc=np.unique(v,return_inverse=True)
    assert np.array_equal(q.pos,vc[i]) and np.allclose(q.ts,t[i],rtol=1e-14,atol=1e-12) and np.array_equal(np.unique(q.ts,return_inverse=True)[1],np.unique(t[i],return_inverse=True)[1])
    return q,d,i,u,v,t,dest,vc
def diffusion(n):
    tic=time.time();q,d,ix,u,v,t,dest,vc=source(n)
    N=max(u.max(),v.max())+1;L=len(u);M=len(dest)
    bip=not np.intersect1d(u,dest).size
    # Freeze the walk operator at a regular past event boundary. The sender vector is current.
    step=256 if L<200000 else 1024
    end=np.searchsorted(t,t[ix]);bound=end//step*step
    uniq,beg=np.unique(bound,return_index=True)
    b=np.lib.format.open_memmap('temp/'+n+'_walk.npy','w+',dtype='float32',shape=(len(ix),M,12));b[:]=0
    hi=np.searchsorted(t,t);rows=np.arange(L)
    # sparse exact sender profiles at request time
    per=np.argsort(u,kind='stable');offsets=np.cumsum(np.r_[0,np.bincount(u,minlength=N)])
    inc=np.argsort(v,kind='stable');ioff=np.cumsum(np.r_[0,np.bincount(v,minlength=N)])
    def leg(k):
        s=u[k];e=np.r_[per[offsets[s]:offsets[s+1]],inc[ioff[s]:ioff[s+1]]]
        e=e[t[e]<t[k]];return e,np.where(u[e]==s,v[e],u[e])
    cache=sp.csr_matrix((N,N),dtype='f');old=0
    for block,(r,start) in enumerate(zip(uniq,beg)):
        r=hi[r]
        stop=beg[block+1] if block+1<len(uniq) else len(ix)
        if r==0:continue
        profiles=[leg(k) for k in ix[start:stop]]
        hist=np.concatenate([p[0] for p in profiles]);adj=np.concatenate([p[1] for p in profiles])
        sender=np.repeat(np.arange(stop-start),[len(p[0]) for p in profiles])
        for j,horizon in enumerate([1200,15000,0]):
            low=hi[max(0,r-12*horizon)] if horizon else old
            ev=rows[low:r]
            weights=np.exp((hi[ev]-r)/horizon).astype('f') if horizon else np.ones(len(ev),'f')
            A=sp.csr_matrix((weights,(u[ev],v[ev])),shape=(N,N))
            if not horizon:
                cache=cache+A;old=r;A=cache
            A=A+A.T
            # Repeated contacts saturate at high volume.
            A.data=np.log1p(A.data)
            degree=np.asarray(A.sum(1)).ravel()
            mat=sp.diags(1/np.maximum(degree,1e-7))@A
            w=np.exp(np.maximum((hi[hist]-end[start:stop][sender])/horizon,-40)).astype('f') if horizon else np.ones(len(hist),'f')
            X=sp.csr_matrix((w,(sender,adj)),shape=(stop-start,N))
            X.data=np.log1p(X.data)
            X=sp.diags(1/np.maximum(np.asarray(X.sum(1)).ravel(),1e-16))@X
            # For bipartite graphs, candidate receivers can only be reached at odd length.
            a=(X@mat).toarray()
            y=mat.T@a.T
            p=y[dest].T if bip else a[:,dest]
            pp=(mat.T@(mat.T@y))[dest].T if bip else y[dest].T
            norm=degree[dest]
            b[start:stop,:,4*j:4*j+4]=np.log1p(np.stack([p*M,pp*M,p*M/(.1+norm)**.5,pp*M/(.1+norm)**.5],axis=2)*10)
    b.flush();print(n,'diffusion',round(time.time()-tic,1),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:list(pool.map(diffusion,sys.argv[1:] or NAMES))
