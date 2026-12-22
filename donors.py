from route import *
def train(bank,seed,shuffle):
    g=np.random.default_rng(seed);torch.manual_seed(seed)
    net=m.Net('combined').to(dev);opt=torch.optim.AdamW(net.parameters(),lr=.0035,weight_decay=.01)
    a,mask,y=bank
    for epoch in range(4):
        for b in np.array_split(g.permutation(1024),16):
            ix=torch.as_tensor(b,device=dev)
            f=a.index_select(0,ix);ok=mask[ix]
            if shuffle:
                loc=torch.rand(ok.shape,device=dev).masked_fill(~ok,2.).argsort(1)
                take=loc.gather(1,(ok.long().cumsum(1)-1).clamp_min(0))
                r=m.twice(m.rel)
                f[:,:,r]=f.gather(1,take[:,:,None].expand_as(f))[:,:,r]
            loss=m.F.cross_entropy(net(f).masked_fill(~ok,-torch.inf),y[ix])
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),3.);opt.step()
    return net.eval()
if __name__=='__main__':
    for n in NAMES:
        bank=m.split(n)
        for sh in [False,True]:
            for j in range(5):
                fn=out/f'{n}_expert{int(sh)}_{j}.pt'
                if not fn.exists():torch.save(train(bank,731+j,sh).cpu().state_dict(),fn)
        del bank
        print(n,flush=True)
