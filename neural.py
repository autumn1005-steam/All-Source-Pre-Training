from paths import *
import torch,torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize
torch.set_num_threads(2)
dev='cuda' if torch.cuda.is_available() else 'cpu'
torch.backends.cuda.matmul.allow_tf32=True
# receiver-level, sender-conditional, and query-level input columns
SCALE=np.ones(54,dtype='f');SCALE[[5,6,9,12]]=10;SCALE[[7,11,16]]=[2,5,.25]
def arrays(n):
    q=pd.read_csv('cache/'+n+'.csv')
    ok=np.load('cache/'+n+'.npz')['ok']
    z=[np.load('cache/'+n+s+'.npy',mmap_mode='r') for s in ['','_plus']]
    return q,ok,z
def pack(q,ok,x,ii):
    v=torch.as_tensor(ok[ii],device=dev)
    y=torch.as_tensor(q.pos.to_numpy()[ii],device=dev)
    a=torch.as_tensor(np.concatenate([t[ii] for t in x],axis=-1)*SCALE,device=dev)
    # Raw absolute evidence plus capped within-catalog deviation in common units.
    mask=v[:,:,None].float()
    cnt=mask.sum(1,keepdim=True).clamp_min(1)
    avg=(a*mask).sum(1,keepdim=True)/cnt
    dif=a-avg
    norm=dif/((dif.square()*mask).sum(1,keepdim=True)/cnt+.0625).sqrt()
    b=torch.cat([a*.4,norm.clamp(-5,5)],2)
    return b.half(),v,y
def columns(mode):
    receiv=list(range(8))+list(range(17,25))
    paths=list(range(8,17))+list(range(25,49))
    if mode=='orig':receiv=receiv[:8];paths=paths[:9]
    if mode=='minus2':paths=[j for j in paths if j not in range(25,35)]
    if mode=='minus3':paths=[j for j in paths if j not in range(40,46)]
    if mode=='minusseq':paths=[j for j in paths if j not in [10,11,12,13,35,36,37,38,39,46,47,48]]
    return receiv,paths
class Score(nn.Module):
    def __init__(self,mode):
        super().__init__();d,r=columns(mode)
        self.pick=d+[i+54 for i in d]+r+[i+54 for i in r]+([] if mode=='orig' else list(range(49,54)))
        self.register_buffer('indices',torch.tensor(self.pick))
        self.d=len(d)*2
        self.mode=mode
        if mode=='flat':
            self.flat=nn.Sequential(nn.Linear(len(self.pick),64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1))
        else:
            self.base=nn.Sequential(nn.Linear(self.d,24),nn.SiLU(),nn.Linear(24,1))
            self.ctx=nn.Sequential(nn.Linear(len(self.pick),48),nn.SiLU(),nn.Linear(48,24),nn.SiLU(),nn.Linear(24,1))
    def forward(self,b):
        a=b.index_select(2,self.indices).float()
        if self.mode=='flat':return self.flat(a).squeeze(-1)
        s=self.base(a[:,:,:self.d])
        # zero the direct interaction increment in the absence of relation evidence
        if self.mode=='orig':active=(a[:,:,self.d:]!=0).any(2,keepdim=True)
        else:active=(a[:,:,self.d:-5]!=0).any(2,keepdim=True)
        return (s+self.ctx(a)*active).squeeze(-1)
def sampling(n):
    q,ok,x=arrays(n);j=np.flatnonzero(q.split=='fit')
    donor=np.random.default_rng(588).permutation(j)[:1024]
    local=np.stack([np.random.default_rng(s).permutation(j)[:32] for s in SEEDS])
    return pack(q,ok,x,donor),pack(q,ok,x,local.ravel())
def train(store,domains,mode,seed=731,reps=4,sham=False):
    torch.manual_seed(seed);g=np.random.default_rng(seed);m=Score(mode).to(dev)
    opt=torch.optim.AdamW(m.parameters(),lr=.0035,weight_decay=.01)
    for epoch in range(reps):
        jobs=[(n,ix) for n in domains for ix in np.array_split(g.permutation(len(store[n][2])),max(1,len(store[n][2])//64))]
        g.shuffle(jobs)
        for n,ix in jobs:
            b,ok,y=store[n];ii=torch.tensor(ix,device=dev)
            a=b.index_select(0,ii);mask=ok[ii];label=y[ii]
            if sham:
                # joint candidate permutation of all relational channels over eligible items only
                j=torch.rand(mask.shape,device=dev).masked_fill(~mask,2.).argsort(1)
                jj=j.gather(1,mask.long().cumsum(1).sub(1).clamp_min(0))
                rel=columns('all')[1];cols=rel+[c+54 for c in rel]
                a[:,:,cols]=a.gather(1,jj[:,:,None].expand_as(a))[:,:,cols]
            logits=m(a).masked_fill(~mask,-torch.inf)
            loss=F.cross_entropy(logits,label)
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),3.)
            opt.step()
    return m.eval()
@torch.no_grad()
def adapt(b,v,y,offset,cols,lam=4.):
    # Penalized update of 32-query conditional likelihood around fixed donor logits
    a=b[:,:,cols].double()
    count=a.shape[2];off=offset.double()
    true=a[torch.arange(len(y),device=dev),y].sum(0)
    gold=off[torch.arange(len(y),device=dev),y].sum()
    def objective(w):
        z=torch.as_tensor(w,device=dev)
        s=(a@z+off).masked_fill(~v,-torch.inf)
        cost=s.logsumexp(1).sum()-gold-true@z+(lam*.5)*(z@z)
        grad=s.softmax(1).reshape(-1)@a.view(-1,count)-true+lam*z
        return cost.item(),grad.cpu().numpy()
    result=minimize(objective,np.zeros(count),method='L-BFGS-B',jac=True,options={'maxiter':200,'ftol':1e-10})
    assert result.success
    out=torch.zeros(108,device=dev);out[cols]=torch.tensor(result.x,device=dev,dtype=out.dtype)
    return out
def run(n,bank,local,variant):
    src=[s for s in NAMES if s!=n]
    if variant=='core':modes=['all','orig','flat','sham']
    else:modes=['minus2','minus3','minusseq']
    models={k:train(bank,src,'all' if k=='sham' else k,sham=k=='sham') for k in modes}
    q,ok,x=arrays(n);ix=np.flatnonzero(q.split!='fit')
    b,v,y=local[n];names=[];ws=[];sources=[]
    if variant=='core':
        for j,s in enumerate(SEEDS):
            sl=slice(j*32,j*32+32)
            models['scratch'+str(s)]=train({n:(b[sl],v[sl],y[sl])},[n],'all',seed=731,reps=60)
    with torch.no_grad():
        for k in modes+(['linear','raw'] if variant=='core' else []):
            if k in modes:
                names.append(k+'_zero');ws.append(torch.zeros(108,device=dev));sources.append(k)
            for j,s in enumerate(SEEDS):
                sl=slice(j*32,j*32+32)
                cols=(models[k].pick if k in modes else list(range(108)) if k=='linear' else list(range(54)))
                off=models[k](b[sl]) if k in modes else torch.zeros_like(v[sl],dtype=torch.float32)
                vec=adapt(b[sl],v[sl],y[sl],off,cols)
                names.append(k+'_'+str(s));ws.append(vec);sources.append(k if k in modes else None)
        if variant=='core':
            for s in SEEDS:
                names.append('scratch_'+str(s));ws.append(torch.zeros(108,device=dev));sources.append('scratch'+str(s))
        W=torch.stack(ws,1)
        ranks=[];losses=[];rng=np.random.default_rng(407)
        for start in range(0,len(ix),128):
            ii=ix[start:start+128]
            a,mask,label=pack(q,ok,x,ii)
            logits=a.float()@W
            for tag,m in models.items():
                jj=[i for i,k in enumerate(sources) if k==tag]
                logits[:,:,jj]+=m(a)[:,:,None]
            logits.masked_fill_(~mask[:,:,None],-torch.inf)
            ri=torch.arange(len(ii),device=dev);gold=logits[ri,label]
            ties=torch.tensor(rng.random(mask.shape),device=dev)
            early=ties<ties[ri,label,None]
            ranks.append((1+((logits>gold[:,None])|((logits==gold[:,None])&early[:,:,None])).sum(1)).cpu().numpy().astype('int16'))
            losses.append((logits.logsumexp(1)-gold).cpu().numpy())
        rank=np.vstack(ranks)
        assert np.isfinite(np.vstack(losses)).all()
        np.savez_compressed('new/'+variant+'_'+n+'.npz',names=names,rank=rank,nll=np.vstack(losses),coef=W.cpu().numpy())
        torch.save({k:m.state_dict() for k,m in models.items()},'new/'+variant+'_'+n+'.pt')
        print(n,variant,[(k,round(float((rank[512:,[i for i,z in enumerate(names) if z.startswith(k+'_') and not z.endswith('zero')]]<=10).mean()),4)) for k in modes+(['linear','scratch'] if variant=='core' else [])],flush=True)
if __name__=='__main__':
    Path('new').mkdir(exist_ok=True)
    torch.manual_seed(731)
    bank={};local={}
    for n in NAMES:
        bank[n],local[n]=sampling(n);print('loaded',n,flush=True)
    for variant in sys.argv[1:] or ['core','ablate']:
        for n in NAMES:
            run(n,bank,local,variant)
