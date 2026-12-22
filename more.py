import model as m
from walk import *
from score import readnet,rank
import torch
m.expanded();dev=m.dev
@torch.no_grad()
def compute(n,stage):
    data=m.load(n);q,ok,x=data;fit=np.flatnonzero(q.split=='fit')
    ii=np.flatnonzero(q.split!='fit')
    models={};W={};w0={};weights=[];ref=[]
    for j,s in enumerate(SEEDS):
        sel=np.random.default_rng(s).permutation(fit)[:32];a,mask,y=m.give(data,sel)
        def add(name,w,coef):
            k=name+'_'+str(s);W[k]=w
            w0[k]=coef
        for tag in (['basket','random','combined','noise'] if stage=='fixed' else ['basket','combined']):
            j0=0 if stage=='fixed' else j
            key=tag+str(j0)
            if key not in models:models[key]=readnet(n,tag,j0)
            z=models[key](a)
            cols=m.twice(m.group(tag))
            w=m.solve(a,mask,y,z,cols,32)
            add(tag,w,{key:1.})
            if stage=='paired':
                zero=torch.zeros_like(z)
                for lam in [32,128]:
                    l=m.solve(a,mask,y,zero,cols,lam)
                    add(tag+'Local'+str(lam),l,{})
                    zaug=torch.cat([a.float(),z[:,:,None]*lam**.5],dim=2)
                    w=m.solve(zaug,mask,y,z,cols+[2*m.D],lam)
                    add(tag+'Trust'+str(lam),w[:-1],{key:1+w[-1].item()*lam**.5})
        if stage=='paired':
            keys=['basket'+str(j),'combined'+str(j)]
            z=torch.stack([models[k](a) for k in keys],dim=2)
            for lam in [32,128,512]:
                off=z.mean(2);zaug=torch.cat([a.float(),z*(lam/2)**.5],dim=2)
                w=m.solve(zaug,mask,y,off,list(range(2*m.D+2)),lam)
                add('mixture'+str(lam),w[:-2],{k:.5+w[-2+h].item()*(lam/2)**.5 for h,k in enumerate(keys)})
    delta=torch.stack(list(W.values()),dim=1);beta=torch.tensor([[w0[name].get(k,0.) for name in W] for k in models],device=dev)
    rng=np.random.default_rng(407);ans=[]
    for st in range(0,len(ii),32):
        idx=ii[st:st+32];a,mask,y=m.give(data,idx)
        logits=torch.stack([net(a) for net in models.values()],dim=2)@beta+a.float()@delta
        ans.append(rank(logits,mask,y,torch.tensor(rng.random(mask.shape),device=dev)))
    r=np.vstack(ans);names=list(W)
    np.savez_compressed(f'ranks/{n}_{stage}.npz',names=names,rank=r,coef=delta.cpu().numpy(),beta=beta.cpu().numpy(),names_beta=list(models))
    print(n,stage,{k:round(float((r[512:,[i for i,z in enumerate(names) if z.startswith(k+'_')]]<=10).mean()),4) for k in dict.fromkeys(s.split('_')[0] for s in names)},flush=True)
if __name__=='__main__':
    for stage in sys.argv[1:] or ['fixed','paired']:
        for n in NAMES:
            file=Path(f'trained/{n}_'+('noise_0.pt' if stage=='fixed' else 'combined_4.pt'))
            if Path(f'ranks/{n}_{stage}.npz').exists():continue
            for _ in range(150):
                if file.exists():break
                time.sleep(2)
            compute(n,stage)
