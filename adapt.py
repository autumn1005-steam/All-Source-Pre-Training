from neural import *
@torch.no_grad()
def compute(n):
    q,ok,x=arrays(n);idx=np.flatnonzero(q.split!='fit')
    b,v,y=pack(q,ok,x,np.concatenate([np.random.default_rng(seed).permutation(np.flatnonzero(q.split=="fit"))[:32] for seed in SEEDS]));nets=[];weights=[];wc=[]
    dcols=columns('all')[0];dcols=dcols+[k+54 for k in dcols]
    for j,s in enumerate(SEEDS):
        raw=torch.load('new/net_'+n+'_'+str(j)+'.pt',map_location=dev,weights_only=True)
        ms={};w={};sl=slice(j*32,j*32+32)
        for k in ['all','sham','flat','lin']:
            if k!='lin':
                m=Score('flat' if k=='flat' else 'all').to(dev);m.load_state_dict(raw[k]);ms[k]=m.eval()
                off=m(b[sl])
            else:off=torch.zeros_like(v[sl],dtype=torch.float)
            for lam in [4,32,256]:
                w[k+str(lam)]=adapt(b[sl],v[sl],y[sl],off,list(range(108)),lam)
        nets.append(ms);weights.append(w);wc.append({k:z.cpu() for k,z in w.items()})
    rng=np.random.default_rng(407);res=[];ll=[]
    for st in range(0,len(idx),48):
        ii=idx[st:st+48];a,mask,label=pack(q,ok,x,ii);f=a.float()
        ties=torch.tensor(rng.random(mask.shape),device=dev)
        ri=torch.arange(len(ii),device=dev);early=ties<ties[ri,label,None]
        h=torch.as_tensor(q.sender_out.to_numpy()[ii],device=dev).float()[:,None]
        rho=h/(h+1)
        out={}
        for j,s in enumerate(SEEDS):
            ms=nets[j];w=weights[j];zz={k:ms[k](a) for k in ms}
            z=zz['all'];ub=ms['all'].base(f[:,:,dcols]).squeeze(-1)
            keys=list(w);sc=dict(zip(keys,(f@torch.stack(list(w.values()),1)).unbind(-1)))
            c=sc['all32'];d=f[:,:,dcols]@w['all32'][dcols]
            p=sc['lin32'];dp=f[:,:,dcols]@w['lin32'][dcols]
            u=ub+rho*d;full=z+rho*c
            cold=torch.as_tensor(q.cold.to_numpy()[ii],device=dev)[:,None]
            # At zero incidence all contextual coordinates vanish. Bypass floating subtraction.
            variants=dict(SwapD=torch.where(cold,z+c,ub+d+(p-dp)),SwapR=torch.where(cold,p,dp+((z+c)-(ub+d))),
                        Adaptive=full,Plain=z+c,Donor=z,Loose=z+sc['all4'],Strong=z+sc['all256'],
                        Disrupted=zz['sham']+rho*sc['sham32'],Simple=zz['flat']+rho*sc['flat32'],
                        Ridge=p,Tight=sc['lin256'],Receiver=u+(p-dp),Relation=dp+(full-u),
                        SoftFlat=zz['flat']+sc['flat32'],SoftNull=zz['sham']+sc['sham32'],
                        Mix=(full+zz['flat']+rho*sc['flat32'])*.5)
            for k,value in variants.items():out[k+'_'+str(s)]=value
        logits=torch.stack(list(out.values()),2)
        logits.masked_fill_(~mask[:,:,None],-torch.inf)
        gold=logits[ri,label]
        res.append((1+((logits>gold[:,None])|((logits==gold[:,None])&early[:,:,None])).sum(1)).cpu().numpy().astype('int16'))
        ll.append((logits.logsumexp(1)-gold).cpu().numpy())
    ranks=np.vstack(res);loss=np.vstack(ll);assert np.isfinite(loss).all()
    np.savez_compressed('new/scale_'+n+'.npz',names=list(out),rank=ranks,nll=loss)
    torch.save(wc,'new/weights_'+n+'.pt')
    print(n,[(k,round((ranks[512:,[i for i,a in enumerate(out) if a.startswith(k+'_')]]<=10).mean(),4)) for k in ['Adaptive','Plain','Donor','Strong','Disrupted','Simple','Ridge']],flush=True)
if __name__=='__main__':
    for n in sys.argv[1:] or NAMES:
        for _ in range(70):
            if Path('new/net_'+n+'_4.pt').exists():break
            time.sleep(2)
        compute(n)
