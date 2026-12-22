from more import *
def fine(n,initial,i,batches,indices,seed,epochs=6):
    torch.manual_seed(seed)
    net=readnet(n,'combined',i) if initial else m.Net('combined').to(dev)
    opt=torch.optim.AdamW(net.parameters(),lr=.0025,weight_decay=.01)
    gen=np.random.default_rng(seed)
    net.train()
    for epoch in range(epochs):
        for k in gen.permutation(indices):
            x,mask,y=batches[k]
            z=net(x).masked_fill(~mask,-torch.inf)
            loss=torch.nn.functional.cross_entropy(z,y)
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),3.);opt.step()
    assert torch.isfinite(loss)
    return net.eval()
def run(n):
    tic=time.time();data=m.load(n);q=data[0];fit=np.flatnonzero(q.split=='fit')
    ix=np.flatnonzero(q.split!='fit')
    models={}
    for j,s in enumerate(SEEDS):
        order=np.random.default_rng(s).permutation(fit)[:3840]
        batches=[m.give(data,idx) for idx in np.array_split(order,60)]
        for k in [512,3840]:
            for initial in [False,True]:
                tag=('Pre' if initial else 'Only')+str(k)+'_'+str(s)
                models[tag]=fine(n,initial,j,batches,k//64,731+j)
        del batches
        print(n,s,round(time.time()-tic,1),flush=True)
    torch.save({k:net.state_dict() for k,net in models.items()},'trained/'+n+'_fine.pt')
    with torch.no_grad():
        rng=np.random.default_rng(407);ranks=[]
        for st in range(0,len(ix),96):
            b,mask,y=m.give(data,ix[st:st+96])
            z=torch.stack([net(b) for net in models.values()],2)
            ranks.append(rank(z,mask,y,torch.tensor(rng.random(mask.shape),device=dev)))
        r=np.vstack(ranks);names=list(models)
        np.savez_compressed(f'ranks/{n}_dose.npz',names=names,rank=r)
        print(n,'done',np.round(np.mean((r[512:]<=10).reshape(-1,5,4),axis=(0,1)),4),flush=True)
if __name__=='__main__':
    for n in sys.argv[1:] or NAMES:
        if not Path(f'ranks/{n}_dose.npz').exists():run(n)
