from route import *
from experts import src
import lightgbm as lgb
def rows(data,idx,limit):
    q,mask,x=data;rg=np.random.default_rng(271);X=[];sizes=[]
    for b in range(0,len(idx),48):
        sub=idx[b:b+48];f=m.give(data,sub)[0].cpu().numpy()
        for j,i in enumerate(sub):
            p=int(q.pos.iloc[i]);items=np.flatnonzero(mask[i]);items=items[items!=p]
            if len(items)>limit:items=rg.choice(items,limit,replace=False)
            v=np.r_[p,items];X.append(f[j,v]);sizes.append(len(v))
    return np.vstack(X),sizes
def train(X,sizes,steps):
    y=np.zeros(len(X),dtype=int);y[np.r_[0,np.cumsum(sizes)[:-1]]]=1
    ds=lgb.Dataset(X.astype('f'),label=y,group=sizes)
    return lgb.train(dict(objective='lambdarank',metric='ndcg',lambdarank_truncation_level=13,num_threads=8,num_leaves=7,min_data_in_leaf=8,learning_rate=.08,max_bin=63,verbose=-1,force_col_wise=True),ds,num_boost_round=steps)
def run(n,model):
    tic=time.time();data=data_for(n);q=data[0];pool=np.flatnonzero(q.split=='fit');ii=np.flatnonzero(q.split!='fit')
    nets={'DonorTree':model}
    for s in SEEDS:
        ix=np.random.default_rng(s).permutation(pool)[:32]
        nets['LocalTree_'+str(s)]=train(*rows(data,ix,10000),24)
    rng=np.random.default_rng(407);raw=[];outcomes=[]
    conflict=np.load(out/(n+'_order.npz'))['conflict'] if n=='Contacts' else None
    for st in range(0,len(ii),64):
        idx=ii[st:st+64];f,mask,y=m.give(data,idx)
        z=np.zeros((*mask.shape,len(nets)),dtype='f');ok=mask.cpu().numpy()
        X=f[mask].float().cpu().numpy()
        for j,net in enumerate(nets.values()):z[:,:,j][ok]=net.predict(X,num_threads=8)
        z=torch.as_tensor(z,device=dev);tie=torch.tensor(rng.random(mask.shape),device=dev)
        raw.append(rank(z.clone(),mask,y,tie))
        if conflict is None:outcomes.append(raw[-1])
        else:
            c=torch.tensor(conflict[idx],device=dev);same=mask&(c==c[torch.arange(len(y),device=dev),y,None])
            before=(mask&~c&~same).sum(1)
            outcomes.append(rank(z,same,y,tie)+before.cpu().numpy()[:,None])
    r=np.vstack(outcomes)
    np.savez_compressed(out/f'{n}_trees.npz',names=list(nets),rank=r,raw=np.vstack(raw))
    print(n,round(time.time()-tic,1),np.round((r[512:]<=10).mean(0),4),flush=True)
if __name__=='__main__':
    bank={}
    for n in NAMES:
        data=data_for(n)
        ids=np.flatnonzero(data[0].split=='fit')
        bank[n]=rows(data,np.random.default_rng(588).permutation(ids)[:1024],31)
    models={}
    for n in sys.argv[1:] or NAMES+EX:
        k=tuple(src(n))
        if k not in models:
            models[k]=train(np.vstack([bank[i][0] for i in k]),sum([bank[i][1] for i in k],[]),48)
        run(n,models[k])
