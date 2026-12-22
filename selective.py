from more import *
@torch.no_grad()
def fit(n):
    data=m.load(n);q=data[0];ii=np.flatnonzero(q.split!='fit');pool=np.flatnonzero(q.split=='fit')
    nets={};W={};B={};trace=[]
    for j,s in enumerate(SEEDS):
        a,mask,y=m.give(data,np.random.default_rng(s).permutation(pool)[:32])
        w=m.solve(a,mask,y,torch.zeros_like(mask,dtype=torch.float),list(range(246)),128)
        for tags,suffix in [(('basket','combined'),''),(('random','noise'),'Null')]:
            keys=[]
            for tag in tags:
                k=tag+str(j);nets[k]=readnet(n,tag,j);keys.append(k)
            z=torch.stack([nets[k](a) for k in keys],2)
            def residual(l):
                p=l.masked_fill(~mask,-torch.inf).softmax(1)
                p[torch.arange(len(y),device=dev),y]-=1
                return -(p[:,:,None]*z.double()).sum((0,1))
            lift=residual(a.double()@w.double())
            az=torch.cat([a.float(),z*8],dim=2)
            for method,c in [('Positive',.5),('Select',0.),('Sparse',-.5)]:
                k=method+suffix+'_'+str(s)
                b=m.solve(az,mask,y,z.sum(2)*c,list(range(248)),128,[(None,None)]*246+[(-c/8,None)]*2)
                coef=(c+b[246:]*8).clamp_min(0)
                gradient=2*(coef-c)-residual(a.double()@b[:246].double()+z.double()@coef.double())
                err=torch.where(coef>1e-5,gradient.abs(),(-gradient).clamp_min(0)).max().item()
                assert err<.025,(n,s,k,err)
                assert (lift.max()>-2*c)==(coef.max()>0) or abs(lift.max()+2*c)<.01
                trace.append([n,s,method+suffix,*lift.tolist(),*coef.tolist(),err])
                W[k]=b[:246];B[k]=dict(zip(keys,coef.tolist()))
    delta=torch.stack(list(W.values()),1)
    beta=torch.tensor([[B[k].get(c,0.) for k in W] for c in nets],device=dev)
    rng=np.random.default_rng(407);out=[]
    for st in range(0,len(ii),64):
        a,mask,y=m.give(data,ii[st:st+64])
        z=torch.stack([v(a) for v in nets.values()],2)@beta+a.float()@delta
        out.append(rank(z,mask,y,torch.tensor(rng.random(mask.shape),device=dev)))
    r=np.vstack(out)
    np.savez_compressed(f'ranks/{n}_select.npz',names=list(W),rank=r,coef=delta.cpu().numpy(),beta=beta.cpu().numpy(),names_beta=list(nets))
    print(n,np.round((r[512:]<=10).reshape(-1,5,6).mean((0,1)),4),flush=True)
    return trace
if __name__=='__main__':
    rows=[]
    for n in NAMES:rows+=fit(n)
    pd.DataFrame(rows,columns='domain seed method local_gain1 local_gain2 weight1 weight2 kkt'.split()).to_csv('selection.csv',index=False)
