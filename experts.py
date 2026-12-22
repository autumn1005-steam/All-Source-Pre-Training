from route import *
def src(n):return [k for k in NAMES if k!=(n if n in NAMES else 'Contacts')]
def loadnets(n,j,sh):
    nets=network(n,j,sh)
    for d in src(n):
        net=m.Net('combined')
        net.load_state_dict(torch.load(out/f'{d}_expert{int(sh)}_{j}.pt',map_location='cpu',weights_only=True))
        nets.append(net.to(dev).eval())
    return nets
def scores(nets,a,mask):
    raw=torch.stack([net(a) for net in nets],2)
    lp=raw-raw.masked_fill(~mask[:,:,None],-torch.inf).logsumexp(1,keepdim=True)
    prior=mask.sum(1,keepdim=True).float().log()[:,:,None]
    z=lp+prior
    return z
modes=['Separate','Union','Evidence','Consensus','Blend']
def maps(z,mode):
    if mode=='Separate':return z[:,:,2:]
    if mode=='Union':return z
    if mode=='Evidence':return z.clamp(0,6.)
    if mode=='Consensus':
        return torch.cat([z[:,:,:2],z[:,:,2:].logsumexp(2,keepdim=True)-np.log(6)],2)
    if mode=='Blend':
        return torch.cat([z[:,:,:2],z[:,:,2:].clamp(0,6.)],2)
def fit_one(a,mask,y,z,mode):
    g=maps(z,mode)
    p=torch.zeros(g.shape[2],device=dev)
    if mode!='Separate':p[:2]=.5
    u=torch.cat([a.float(),g*8],2)
    b=m.solve(u,mask,y,g@p,list(range(u.shape[2])),128,[(None,None)]*246+[(-v/8.,None) for v in p.tolist()])
    return torch.cat([b[:246],p+8*b[246:]])
@torch.no_grad()
def run(n,sh):
    tic=time.time()
    data=data_for(n);q=data[0];pool=np.flatnonzero(q.split=='fit');ii=np.flatnonzero(q.split!='fit')
    nets=[];coef={};names=[]
    for j,s in enumerate(SEEDS):
        net=loadnets(n,j,sh);nets.append(net)
        a,mask,y=m.give(data,np.random.default_rng(s).permutation(pool)[:32])
        z=scores(net,a,mask)
        for mode in modes:
            coef[j,mode]=fit_one(a,mask,y,z,mode)
            names.append(mode+('Null' if sh else '')+'_'+str(s))
    rng=np.random.default_rng(407);outcomes=[]
    delta=torch.stack([b[:246] for b in coef.values()],1)
    for st in range(0,len(ii),72):
        a,mask,y=m.give(data,ii[st:st+72]);logits=[]
        for j,net in enumerate(nets):
            z=scores(net,a,mask)
            for mode in modes:logits.append(maps(z,mode)@coef[j,mode][246:])
        v=a.float()@delta+torch.stack(logits,2)
        outcomes.append(rank(v,mask,y,torch.tensor(rng.random(mask.shape),device=dev)))
    r=np.vstack(outcomes)
    np.savez_compressed(out/f'{n}_source{int(sh)}.npz',names=names,rank=r,**{k:v.cpu().numpy() for k,v in zip(names,coef.values())})
    print(n,sh,round(time.time()-tic,1),np.round((r[512:]<=10).reshape(-1,5,len(modes)).mean((0,1)),4),flush=True)
if __name__=='__main__':
    for n in sys.argv[2:] or NAMES:run(n,sys.argv[1]=='null')
