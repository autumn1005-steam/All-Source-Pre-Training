from route import *
# M(z): novelty-stage profile plus recent arrival evidence. Fixed before evaluating new models.
def design(mem,a):
    stage=mem[:,:,:3].mean(2)
    cold=(1+torch.expm1(a[:,:,49].float()/.4)/4).rsqrt()
    prior=stage*cold
    return prior,torch.cat([mem[:,:,:5]*3.,prior[:,:,None]*4],2)
def experiment(n):
    return n not in EX
@torch.no_grad()
def run(n):
    tic=time.time();data=data_for(n);q=data[0]
    ii=np.flatnonzero(q.split!='fit');pool=np.flatnonzero(q.split=='fit')
    mem=np.load(out/(n+'_mem.npy'),mmap_mode='r')
    conflict=np.load(out/(n+'_order.npz'))['conflict'] if n=='Contacts' else None
    def give(idx):
        a,mask,y=m.give(data,idx)
        bias,x=design(torch.as_tensor(mem[idx],device=dev),a)
        return torch.cat([a.float(),x],2),mask,y,bias
    nets={};W={};B={};off={}
    for j,s in enumerate(SEEDS):
        ix=np.random.default_rng(s).permutation(pool)[:32]
        a,mask,y,prior=give(ix)
        for t,tag in enumerate(['basket','combined','random','noise']):nets[j,t]=readnet(n if n in NAMES else 'Contacts',tag,j)
        z=torch.stack([nets[j,t](a) for t in range(4)],2)
        for tag in ['Main','Null','Local','Local32','Learn','Bias','Cal']:
            sources=[] if tag.startswith('Local') else [2,3] if tag=='Null' else [0,1]
            lam=32 if tag=='Local32' else 128
            strength=0 if tag in ['Learn','Cal'] else 1.
            x=a[:,:,:246] if tag in ['Cal','Bias'] else a
            logit=strength*prior
            bounds=[(None,None)]*x.size(2)
            if sources:
                x=torch.cat([x,z[:,:,sources]*8],2)
                logit=logit+z[:,:,sources].mean(2)
                bounds+=[(-.0625,None)]*2
            b=m.solve(x,mask,y,logit,list(range(x.size(2))),lam,bounds)
            k=tag+'_'+str(s)
            co={};w=torch.zeros(a.size(2),device=dev)
            if sources:
                co={(j,t):.5+8*b[-2+l].item() for l,t in enumerate(sources)};b=b[:-2]
            w[:len(b)]=b
            W[k]=w;B[k]=co;off[k]=strength
    delta=torch.stack(list(W.values()),1)
    beta=torch.tensor([[B[k].get(c,0.) for k in W] for c in nets],device=dev)
    alpha=torch.tensor(list(off.values()),device=dev)
    rng=np.random.default_rng(407);outcomes=[];raw=[]
    for st in range(0,len(ii),64):
        idx=ii[st:st+64];a,mask,y,prior=give(idx)
        z=torch.stack([net(a) for net in nets.values()],2)@beta+a@delta+prior[:,:,None]*alpha
        tie=torch.tensor(rng.random(mask.shape),device=dev)
        raw.append(rank(z.clone(),mask,y,tie))
        if conflict is None:outcomes.append(raw[-1])
        else:
            c=torch.tensor(conflict[idx],device=dev)
            k=torch.arange(len(y),device=dev)
            same=mask&(c==c[k,y,None]);before=(mask&~c&c[k,y,None]).sum(1)
            outcomes.append(rank(z,same,y,tie)+before.cpu().numpy()[:,None])
    r=np.vstack(outcomes)
    np.savez_compressed(out/f'{n}_fusion.npz',names=list(W),rank=r,raw=np.vstack(raw),beta=beta.cpu().numpy(),coef=delta.cpu().numpy(),alpha=alpha.cpu().numpy())
    print(n,round(time.time()-tic,1),np.round((r[512:]<=10).reshape(-1,5,7).mean((0,1)),4),flush=True)
if __name__=='__main__':
    for n in sys.argv[1:] or NAMES+EX:run(n)
