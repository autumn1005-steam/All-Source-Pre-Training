from timed import *
import torch,torch.nn as nn
from torch.nn import functional as F
from scipy.optimize import minimize
torch.set_num_threads(2)
dev='cuda' if torch.cuda.is_available() else 'cpu'
torch.backends.cuda.matmul.allow_tf32=True
D=99;scales=np.ones(D,dtype='f');scales[[5,6,9,12]]=10;scales[[7,11,16]]=[2,5,.25]
dest=list(range(8))+list(range(17,25))+list(range(66,84))
rel=list(range(8,17))+list(range(25,49))+list(range(54,66))+list(range(84,99))
def twice(l):return l+[j+D for j in l]
def expanded():
    global D,scales,dest,rel
    if D==123:return
    D=123;scales=np.r_[scales,np.ones(24,dtype='f')]
    dest=dest+list(range(99,105));rel=rel+list(range(105,123))
def load(n):
    q=pd.read_csv(ROOT/'cache'/(n+'.csv'))
    x=[np.load(ROOT/'cache'/(n+s+'.npy'),mmap_mode='r') for s in ['','_plus']]
    x+=[np.load('temp/'+n+s+'.npy',mmap_mode='r') for s in ['_walk','_time']]
    if D==123:x.append(np.load('temp/'+n+'_basket.npy',mmap_mode='r'))
    m=np.load(ROOT/'cache'/(n+'.npz'))['ok']
    return q,m,x
def give(data,idx):
    q,m,x=data
    mask=torch.as_tensor(m[idx],device=dev)
    label=torch.as_tensor(q.pos.to_numpy()[idx],device=dev)
    f=torch.as_tensor(np.concatenate([a[idx] for a in x],axis=-1)*scales,device=dev)
    # Remove the fixed catalog scaling of the walk buffer and use observed receiver count.
    f[:,:,54:66]=torch.log1p(torch.expm1(f[:,:,54:66])*torch.expm1(f[:,:1,52:53])/f.shape[1])
    valid=mask[:,:,None].float();n=valid.sum(1,keepdim=True)
    dx=f-(f*valid).sum(1,keepdim=True)/n
    z=dx/((dx.square()*valid).sum(1,keepdim=True)/n+.0625).sqrt()
    return torch.cat([f*.4,z.clamp(-5,5)],2).half(),mask,label
def split(n):
    data=load(n);q=data[0];fit=np.flatnonzero(q.split=='fit')
    j=np.random.default_rng(588).permutation(fit)[:1024]
    arrays=[give(data,i) for i in np.array_split(j,12)]
    return tuple(torch.cat(a,0) for a in zip(*arrays))
def subset(n):
    data=load(n);fit=np.flatnonzero(data[0].split=='fit')
    j=np.concatenate([np.random.default_rng(s).permutation(fit)[:32] for s in SEEDS])
    return give(data,j)
def group(tag):
    if tag in ['basket','random']:return list(range(54))+list(range(99,123))
    if tag=='nowalk':return [i for i in range(D) if i<54 or i>=66]
    if tag=='noclock':return list(range(66))
    return list(range(D))
class Net(nn.Module):
    def __init__(self,tag):
        super().__init__()
        d=[i for i in dest if i in group(tag)];r=[i for i in rel if i in group(tag)]
        self.d=2*len(d);self.r=2*len(r)
        self.register_buffer('cols',torch.tensor(twice(d)+twice(r)+list(range(49,54))))
        self.base=nn.Sequential(nn.Linear(self.d,32),nn.SiLU(),nn.Linear(32,1))
        self.body=nn.Sequential(nn.Linear(self.d+self.r+5,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1))
    def forward(self,f):
        x=f.index_select(2,self.cols).float()
        v=self.base(x[:,:,:self.d]);h=self.body(x)
        return (v+h*(x[:,:,self.d:-5]!=0).any(2,keepdim=True)).squeeze(-1)
def train(bank,n,tag,seed):
    g=np.random.default_rng(seed);torch.manual_seed(seed)
    model=Net(tag).to(dev);opt=torch.optim.AdamW(model.parameters(),lr=.0035,weight_decay=.01)
    flip=twice(rel)
    for epoch in range(4):
        jobs=[(d,k) for d in NAMES if d!=n for k in np.array_split(g.permutation(1024),16)]
        g.shuffle(jobs)
        for d,k in jobs:
            a,mask,y=bank[d];i=torch.as_tensor(k,device=dev)
            f=a.index_select(0,i);m=mask[i]
            if tag in ['shuffle','random','noise']:
                loc=torch.rand(m.shape,device=dev).masked_fill(~m,2.).argsort(1)
                take=loc.gather(1,(m.long().cumsum(1)-1).clamp_min(0))
                f[:,:,flip]=f.gather(1,take[:,:,None].expand_as(f))[:,:,flip]
            score=model(f).masked_fill(~m,-torch.inf)
            loss=F.cross_entropy(score,y[i]);opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),3.);opt.step()
    return model.eval()
def solve(a,mask,y,off,cols,lam,bounds=None):
    X=a[:,:,cols].double();o=off.double()
    gold=X[torch.arange(len(y),device=dev),y].sum(0)
    def objective(w):
        z=torch.as_tensor(w,device=dev)
        s=(X@z+o).masked_fill(~mask,-torch.inf)
        cost=s.logsumexp(1).sum()-gold@z+.5*lam*(z@z)
        grad=s.softmax(1).reshape(-1)@X.reshape(-1,len(cols))-gold+lam*z
        return cost.item(),grad.cpu().numpy()
    result=minimize(objective,np.zeros(len(cols)),jac=True,bounds=bounds,method='L-BFGS-B',options={'maxiter':200,'ftol':1e-10})
    assert result.success
    w=torch.zeros(a.shape[2],device=dev);w[cols]=torch.as_tensor(result.x,device=dev,dtype=torch.float)
    return w
def build(tags,seeds):
    Path('trained').mkdir(exist_ok=True)
    bank={n:split(n) for n in NAMES}
    for n in NAMES:
        tic=time.time()
        for i in seeds:
            for tag in tags:
                fn=Path(f'trained/{n}_{tag}_{i}.pt')
                if fn.exists():continue
                model=train(bank,n,tag,731+i)
                torch.save(model.cpu().state_dict(),fn)
        print(n,round(time.time()-tic,1),flush=True)
if __name__=='__main__':
    if 'large' in sys.argv:
        expanded();build(['basket','random','combined','noise'],[0]);build(['basket','combined'],range(1,5))
    elif 'pilot' in sys.argv:build(['full','nowalk','noclock','shuffle'],[0])
    else:build(['full','shuffle'],range(5))
