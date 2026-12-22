from route import *
from neural import Score
from scipy.sparse.csgraph import connected_components
def topology(n):
    # Only process closed time stamps. Maintain transitive closure on an acyclic prefix.
    root=ROOT if n in NAMES else Path('extra')
    d=pd.read_csv(root/'data'/('ml_'+n+'.csv'),usecols=['u','i','ts'])
    q=pd.read_csv(root/'cache'/(n+'.csv'))
    u=d.u.to_numpy(int);v=d.i.to_numpy(int);t=d.ts.to_numpy()
    dest=np.unique(v);N=max(u.max(),v.max())+1
    idx=q.row.to_numpy();end=np.searchsorted(t,t[idx]);lo=end[0]
    A=sp.csr_matrix((np.ones(lo),(u[:lo],v[:lo])),shape=(N,N))
    parts=connected_components(A,directed=True,connection='strong')[1]
    size=int(np.bincount(parts).max())
    if size>1 or A.diagonal().any():return ('cycle',size,0,0)
    # In disjoint graphs such a path cannot reach an issuing node.
    if len(np.intersect1d(u,v))==0:return ('disjoint',size,0,0)
    reach=np.zeros((N,N),bool);incoming=np.zeros((len(q),len(dest)),bool)
    edges=d.drop_duplicates(['u','i']).index.to_numpy();a=0
    live=True
    for j,r in enumerate(end):
        stop=np.searchsorted(edges,r)
        while a<stop and live:
            e=edges[a];a+=1;x=u[e];y=v[e]
            if reach[y,x] or x==y:live=False;break
            if reach[x,y]:continue
            p=reach[:,x].copy();p[x]=True
            b=reach[y].copy();b[y]=True
            reach[np.ix_(p,b)]=True
        if live:incoming[j]=reach[dest,u[idx[j]]]
    ok=np.load(root/'cache'/(n+'.npz'))['ok']
    blocked=incoming&ok;gold=blocked[np.arange(len(q)),q.pos.to_numpy()]
    np.savez_compressed(out/(n+'_order.npz'),conflict=blocked)
    pd.DataFrame({'row':q.row,'split':q.split,'catalog':ok.sum(1),'demoted':blocked.sum(1),'true_demoted':gold}).to_csv(out/(n+'_ordering.csv'),index=False)
    return ('prefix',size,blocked.sum(),gold.sum())
@torch.no_grad()
def score_contacts():
    n='Contacts';data=data_for(n);q=data[0];ii=np.flatnonzero(q.split!='fit')
    conflict=np.load(out/(n+'_order.npz'))['conflict']
    p=np.load('ranks/Contacts_select.npz');b=np.load('ranks/Contacts_paired.npz')
    oldcols=m.twice(list(range(54)));models=[];coefs=[];keys=[];pool=np.flatnonzero(q.split=='fit')
    for j,s in enumerate(SEEDS):
        net=Score('all').to(dev)
        net.load_state_dict(torch.load(f'trained/net_Contacts_{j}.pt',map_location=dev,weights_only=True)['all'])
        nets=network(n,j,False)+network(n,j,True)
        models.append([net.eval()]+nets)
        a,mask,y=m.give(data,np.random.default_rng(s).permutation(pool)[:32])
        w=m.solve(a,mask,y,net(a[:,:,oldcols]),oldcols,32)
        wlist=[w];scales=[[1,0,0,0,0]]
        for k in ['combinedLocal32','combinedLocal128','Positive','PositiveNull']:
            z=b if k.startswith('combined') else p
            i=list(z['names']).index(k+'_'+str(s))
            wlist.append(torch.tensor(z['coef'][:,i],device=dev))
            row=[0.]*5
            for t,tag in enumerate(['basket','combined','random','noise']):
                col=tag+str(j)
                if col in z['names_beta']:row[t+1]=z['beta'][list(z['names_beta']).index(col),i]
            scales.append(row)
        coefs.append((torch.stack(wlist,1),torch.tensor(scales,device=dev,dtype=torch.float).T))
        keys.extend([k+'_'+str(s) for k in ['Plain','combinedLocal32','combinedLocal128','Positive','PositiveNull']])
    rng=np.random.default_rng(407);outcomes=[];raw=[]
    for st in range(0,len(ii),64):
        idx=ii[st:st+64];a,mask,y=m.give(data,idx);z=[]
        for nets,(w,sc) in zip(models,coefs):
            v=torch.stack([nets[0](a[:,:,oldcols])]+[net(a) for net in nets[1:]],2)
            z.append(a.float()@w+v@sc)
        z=torch.cat(z,2);tie=torch.tensor(rng.random(mask.shape),device=dev)
        raw.append(rank(z.clone(),mask,y,tie))
        c=torch.tensor(conflict[idx],device=dev)
        # Lexicographic order by compatibility, then by original score. Include every candidate.
        k=torch.arange(len(y),device=dev)
        same=mask&(c==c[k,y,None]);before=(mask&~c&c[k,y,None]).sum(1)
        outcomes.append(rank(z,same,y,tie)+before.cpu().numpy()[:,None])
    np.savez_compressed(out/'Contacts_rank.npz',names=keys,rank=np.vstack(outcomes),raw=np.vstack(raw))
    for z in [raw,outcomes]:print(np.round((np.vstack(z)[512:]<=10).reshape(-1,5,5).mean((0,1)),5))
if __name__=='__main__':
    d=[]
    for n in NAMES+EX:
        row=[n,*topology(n)];print(row,flush=True);d.append(row)
    pd.DataFrame(d,columns='domain kind largest_component demotions true_demotions'.split()).to_csv(out/'topology.csv',index=False)
    score_contacts()
