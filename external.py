from external_features import EX
import os
os.chdir('extra')
from more import *
from neural import Score
@torch.no_grad()
def run(n):
    data=m.load(n);q=data[0];ii=np.flatnonzero(q.split!='fit');pool=np.flatnonzero(q.split=='fit')
    nets={};W={};B={};oldcols=m.twice(list(range(54)))
    for j,s in enumerate(SEEDS):
        a,mask,y=m.give(data,np.random.default_rng(s).permutation(pool)[:32])
        name='Plain_'+str(s)
        net=Score('all').to(dev)
        net.load_state_dict(torch.load(f'../trained/net_Contacts_{j}.pt',map_location=dev,weights_only=True)['all'])
        nets[name]=lambda a,net=net:net(a[:,:,oldcols])
        W[name]=m.solve(a,mask,y,nets[name](a),oldcols,32)
        B[name]={name:1.}
        for lam in [32,128]:
            k='combinedLocal'+str(lam)+'_'+str(s)
            W[k]=m.solve(a,mask,y,torch.zeros_like(mask,dtype=torch.float),list(range(246)),lam)
            B[k]={}
        for tags,suffix in [(('basket','combined'),''),(('random','noise'),'Null')]:
            keys=[]
            for tag in tags:
                k=tag+str(j);net=m.Net(tag).to(dev)
                net.load_state_dict(torch.load(f'../trained/Contacts_{tag}_{j}.pt',map_location=dev,weights_only=True))
                nets[k]=net.eval();keys.append(k)
            z=torch.stack([nets[k](a) for k in keys],2)
            az=torch.cat([a.float(),z*8],dim=2)
            k='Positive'+suffix+'_'+str(s)
            b=m.solve(az,mask,y,z.mean(2),list(range(248)),128,[(None,None)]*246+[(-.5/8,None)]*2)
            W[k]=b[:246];B[k]=dict(zip(keys,(.5+b[246:]*8).clamp_min(0).tolist()))
    delta=torch.stack(list(W.values()),1)
    beta=torch.tensor([[B[k].get(c,0.) for k in W] for c in nets],device=dev)
    rng=np.random.default_rng(407);out=[]
    for st in range(0,len(ii),32):
        a,mask,y=m.give(data,ii[st:st+32])
        z=torch.stack([v(a) for v in nets.values()],2)@beta+a.float()@delta
        out.append(rank(z,mask,y,torch.tensor(rng.random(mask.shape),device=dev)))
    r=np.vstack(out)
    np.savez_compressed(f'ranks/{n}.npz',names=list(W),rank=r,coef=delta.cpu().numpy(),beta=beta.cpu().numpy(),names_beta=list(nets))
    print(n,np.round((r[512:]<=10).reshape(-1,5,5).mean((0,1)),4),flush=True)
if __name__=='__main__':
    for n in sys.argv[1:] or EX:
        for _ in range(900):
            if Path(n+'.csv').exists():break
            time.sleep(2)
        run(n)
