from route import *
from score import rank
def learn(A,uu,vv,neg,seed,L):
    torch.manual_seed(seed)
    N,M=A.shape
    E=torch.nn.Parameter(torch.randn(N+M,64,device=dev)*.1)
    opt=torch.optim.Adam([E],lr=.01)
    def embed():
        if not L:return E
        z=torch.sparse.mm(G,E)
        return (E+z+torch.sparse.mm(G,z))/3.
    if L:
        i,j=torch.where(A>0);j=j+N
        indices=torch.stack([torch.cat([i,j]),torch.cat([j,i])])
        d=torch.bincount(indices[0],minlength=N+M).clamp_min(1).float().rsqrt()
        G=torch.sparse_coo_tensor(indices,d[indices[0]]*d[indices[1]],(N+M,N+M)).coalesce()
    for epoch in range(50):
        b=torch.randint(0,len(uu),(4096,),device=dev)
        u=uu[b];v=vv[b]+N
        r=(torch.rand(4096,device=dev)*neg[1][u]).long()
        k=neg[0][u,r]+N
        f=embed();loss=m.F.softplus((f[u]*(f[k]-f[v])).sum(1)).mean()
        loss+=1e-4*sum(E[x].square().sum(1).mean() for x in (u,v,k))
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    assert torch.isfinite(loss)
    f=embed().detach();v=f[:N]@f[N:].T
    v[A.sum(1)==0]=0;v[:,A.sum(0)==0]=0
    return v
def run(n):
    start=time.time();data=data_for(n);q,ok,x=data
    root=ROOT if n in NAMES else Path('extra')
    d=pd.read_csv(root/'data'/('ml_'+n+'.csv'),usecols=['u','i','ts'])
    t=d.ts.to_numpy();u=d.u.to_numpy(int);v=d.i.to_numpy(int);dest,vc=np.unique(v,return_inverse=True)
    N=u.max()+1;M=len(dest);train=np.searchsorted(t,t[int(.70*len(t))])
    A=torch.zeros(N,M,device=dev);A[u[:train],vc[:train]]=1
    cols=A.sum(0)>0
    avail=(A==0)&cols[None,:]
    neg=(avail.int().argsort(1,descending=True),avail.sum(1))
    uu,vv=torch.where((A>0)&(neg[1][:,None]>0))
    models={}
    for L in [0,2]:
        for s in SEEDS:
            models[('LightGCN' if L else 'BPR')+'_'+str(s)]=learn(A,uu,vv,neg,s,L)
    K=A.T@A;I=torch.eye(M,device=dev);P=torch.linalg.inv(K.double()+100*I)
    B=(-P/P.diag()[None,:]).float();B.fill_diagonal_(0)
    norm=K.diag().clamp_min(1).rsqrt();C=K*norm[:,None]*norm[None,:];C.fill_diagonal_(0)
    ids=np.flatnonzero(q.split!='fit');rng=np.random.default_rng(407)
    conflict=np.load(out/(n+'_order.npz'))['conflict'] if n=='Contacts' else None
    outcomes=[];raw=[]
    for st in range(0,len(ids),128):
        idx=ids[st:st+128];sender=torch.as_tensor(u[q.row.to_numpy()[idx]],device=dev)
        mask=torch.as_tensor(ok[idx],device=dev);y=torch.as_tensor(q.pos.to_numpy()[idx],device=dev)
        candidates=torch.as_tensor(dest,device=dev)
        h=((~mask)&(candidates[None,:]!=sender[:,None])&cols[None,:]).float()
        seed=torch.tensor(rng.random(mask.shape),device=dev)
        scores={k:v[sender] for k,v in models.items()}
        scores['Cosine']=h@C;scores['EASE']=h@B
        for k,view,j in [('Popularity',0,0),('Recency',0,5),('Recent100',0,3),('Transition',1,18),('CoAdopt',1,24),('Walk',2,1)]:
            scores[k]=torch.tensor(x[view][idx,:,j],device=dev)
        z=torch.stack(list(scores.values()),2)
        raw.append(rank(z.clone(),mask,y,seed))
        if conflict is None:outcomes.append(raw[-1])
        else:
            c=torch.tensor(conflict[idx],device=dev)
            same=mask&(c==c[torch.arange(len(y),device=dev),y,None])
            before=(mask&~c&~same).sum(1)
            outcomes.append(rank(z,same,y,seed)+before.cpu().numpy()[:,None])
    r=np.vstack(outcomes)
    np.savez_compressed(out/f'{n}_base.npz',names=list(scores),rank=r,raw=np.vstack(raw),prefix=train,unique=int(A.sum().item()))
    print(n,round(time.time()-start,1),np.round(np.mean(r[512:]<=10,axis=0),3),flush=True)
if __name__=='__main__':
    torch.backends.cuda.matmul.allow_tf32=False
    for n in sys.argv[1:] or NAMES+EX:run(n)
