from model import *
def readnet(n,tag,i):
    net=Net(tag).to(dev)
    net.load_state_dict(torch.load(f'trained/{n}_{tag}_{i}.pt',map_location=dev,weights_only=True))
    return net.eval()
def rank(logits,m,y,rand):
    logits.masked_fill_(~m[:,:,None],-torch.inf)
    j=torch.arange(len(y),device=dev)
    gold=logits[j,y];tie=rand<rand[j,y,None]
    assert torch.isfinite(gold).all()
    return (1+((logits>gold[:,None])|((logits==gold[:,None])&tie[:,:,None])).sum(1)).cpu().numpy().astype('int16')
@torch.no_grad()
def score(n,trial):
    data=load(n);q,ok,x=data;fit=np.flatnonzero(q.split=='fit')
    sel=np.concatenate([np.random.default_rng(s).permutation(fit)[:32] for s in SEEDS])
    v=[give(data,j) for j in np.array_split(sel,5)]
    ii=np.flatnonzero(q.split!='fit')
    models={};coefs={};indices=[];betas=[]
    for j,s in enumerate(SEEDS):
        a,mask,y=v[j]
        for tag in (['local','full','shuffle','nowalk','noclock'] if trial=='pilot' else ['full','shuffle','local']):
            k=(tag,0 if trial=='pilot' else j)
            if tag!='local':
                if k not in models:models[k]=readnet(n,*k)
                f=models[k](a)
            else:f=torch.zeros_like(mask,dtype=torch.float);k=None
            for lam in ([4,32,128] if tag in ['local','full'] else [32]):
                name=f'{tag}{lam}_{s}'
                c=twice(group(tag));w=solve(a,mask,y,f,c,lam)
                coefs[name]=w;indices.append(k);betas.append(1.)
                if lam==32 and tag in ['full','shuffle'] and trial!='pilot':
                    # Fit source trust and target correction jointly. Shared scalar penalty one.
                    z=torch.cat([a.float(),(f*32**.5)[:,:,None]],2)
                    w=solve(z,mask,y,f,c+[2*D],lam)
                    coefs[f'trust{tag}_{s}']=w[:-1];indices.append(k);betas.append(1+32**.5*w[-1].item())
    W=torch.stack(list(coefs.values()),1);beta=torch.tensor(betas,device=dev)
    keys=list(models);columns=[0 if k==None else 1+keys.index(k) for k in indices]
    rng=np.random.default_rng(407);ans=[]
    for start in range(0,len(ii),48):
        idx=ii[start:start+48]
        a,m,y=give(data,idx)
        logit=torch.stack([torch.zeros_like(m,dtype=torch.float)]+[net(a) for net in models.values()],2)
        z=a.float()@W+logit[:,:,columns]*beta
        rand=torch.as_tensor(rng.random(m.shape),device=dev)
        ans.append(rank(z,m,y,rand))
    r=np.vstack(ans);names=list(coefs)
    np.savez_compressed('ranks/'+n+'_'+trial+'.npz',names=names,rank=r,betas=betas,coef=W.cpu().numpy())
    print(n,trial,{k:round(float((r[512:,[i for i,z in enumerate(names) if z.startswith(k+'_')]]<=10).mean()),4) for k in dict.fromkeys(s.split('_')[0] for s in names)},flush=True)
if __name__=='__main__':
    Path('ranks').mkdir(exist_ok=True)
    for trial in sys.argv[1:] or ['pilot','main']:
        for n in NAMES:
            if not Path('ranks/'+n+'_'+trial+'.npz').exists():
                file=Path(f"trained/{n}_"+('shuffle_0.pt' if trial=='pilot' else 'shuffle_4.pt'))
                for _ in range(120):
                    if file.exists():break
                    time.sleep(2)
                score(n,trial)
