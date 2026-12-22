from more import *
from external_features import EX
out=Path('routes')
out.mkdir(exist_ok=True)
def data_for(n):
    if n not in EX:return m.load(n)
    q=pd.read_csv('extra/cache/'+n+'.csv');mask=np.load('extra/cache/'+n+'.npz')['ok']
    x=[np.load('extra/'+s.format(n),mmap_mode='r') for s in ['cache/{}.npy','cache/{}_plus.npy','temp/{}_walk.npy','temp/{}_time.npy','temp/{}_basket.npy']]
    return q,mask,x
def network(n,j,sh):
    return [readnet(n if n not in EX else 'Contacts',k,j) for k in (['random','noise'] if sh else ['basket','combined'])]
def channels(a,mask,nets):
    w=mask.float();w=(w/w.sum(1,keepdim=True))[:,:,None];hs=[];zs=[]
    for net in nets:
        f=a.index_select(2,net.cols).float()
        b=net.base[:-1](f[:,:,:net.d]);r=net.body[:-1](f)
        on=(f[:,:,net.d:-5]!=0).any(2,keepdim=True)
        zs.append(net.base[-1](b)+net.body[-1](r)*on)
        hs.extend([b,r*on])
    z=torch.cat(zs,2);h=torch.cat(hs,2)
    z=z-(z*w).sum(1,keepdim=True)
    h=h-(h*w).sum(1,keepdim=True)
    h=(h/((w*h.square()).sum(1,keepdim=True)+.25).sqrt()).clamp(-5,5)
    def level(x,th):
        return torch.stack([x>k for k in th],2).long().sum(2)
    sender=level(a[:,:,49],[.1,.68,1.30,1.85])
    receiver=level(a[:,:,0],[.68,1.30,1.85,2.76])
    edge=(a[:,:,25]>0).long()+2*(a[:,:,35]>0).long()+4*(a[:,:,105]>0).long()
    # use fixed candidate strata on paths, history and teacher agreement
    hot=(z>2).long();conf=hot[:,:,0]+2*hot[:,:,1]
    def group(i,k):
        return (torch.nn.functional.one_hot(i,k).unsqueeze(-1)*z[:,:,None,:]).flatten(2)
    gs=group(sender,5);gr=group(receiver,5);ge=group(edge,8);gc=group(conf,4)
    return z,h,gs,gr,ge,gc
def design(a,features,mode):
    z,h,s,r,e,c=features
    maps={'Sender':[s],'Pair':[r,e],'JointRoute':[s,r,e,c],'Latent':[],'Hybrid':[s,r,e,c]}
    parts=maps[mode]
    local=torch.cat([a.float(),h],2) if mode in ('Latent','Hybrid') else a.float()
    # shared coefficient carries half the prior mass; other half split across groups
    if parts:
        f=torch.cat([z*.5]+[v*(.5/len(parts)) for v in parts],2)
    else:f=z
    return local,f
def fit(a,features,mode,mask,y):
    x,g=design(a,features,mode)
    u=torch.cat([x,g*8],2)
    b=m.solve(u,mask,y,features[0].mean(2),list(range(u.shape[2])),128,[(None,None)]*x.size(2)+[(-.0625,None)]*g.size(2))
    return torch.cat([b[:x.size(2)],.5+b[x.size(2):]*8])
@torch.no_grad()
def run(n,sh=False):
    modes=['Sender','Pair','JointRoute','Latent','Hybrid']
    label='null' if sh else 'intact'
    tic=time.time();data=data_for(n);q=data[0];pool=np.flatnonzero(q.split=='fit');ii=np.flatnonzero(q.split!='fit')
    nets=[];coef={};names=[]
    for j,s in enumerate(SEEDS):
        net=network(n,j,sh);nets.append(net)
        a,mask,y=m.give(data,np.random.default_rng(s).permutation(pool)[:32])
        f=channels(a,mask,net)
        for mode in modes:
            coef[j,mode]=fit(a,f,mode,mask,y)
            names.append(mode+('Null' if sh else '')+'_'+str(s))
    rng=np.random.default_rng(407);outcomes=[]
    for st in range(0,len(ii),48):
        a,mask,y=m.give(data,ii[st:st+48]);logits=[]
        for j,net in enumerate(nets):
            f=channels(a,mask,net)
            for mode in modes:
                x,g=design(a,f,mode);b=coef[j,mode]
                logits.append(x@b[:x.size(2)]+g@b[x.size(2):])
        outcomes.append(rank(torch.stack(logits,2),mask,y,torch.tensor(rng.random(mask.shape),device=dev)))
    r=np.vstack(outcomes)
    np.savez_compressed(out/f'{n}_{label}.npz',names=names,rank=r,**{k:v.cpu().numpy() for k,v in zip(names,coef.values())})
    print(n,label,round(time.time()-tic,1),np.round((r[512:]<=10).reshape(-1,5,len(modes)).mean((0,1)),4),flush=True)
if __name__=='__main__':
    for n in sys.argv[2:] or NAMES:run(n,sys.argv[1]=='null')
