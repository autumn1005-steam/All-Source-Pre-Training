from more import *
def parts(net,a):
    z=a.index_select(2,net.cols).float()
    b=net.base(z[:,:,:net.d]).squeeze(-1)
    c=net.body(z).squeeze(-1)*(z[:,:,net.d:-5]!=0).any(2)
    return b,c

@torch.no_grad()
def make(n):
    data=m.load(n);q=data[0];pool=np.flatnonzero(q.split=='fit');ii=np.flatnonzero(q.split!='fit')
    nets={};W={};B={};width=2*m.D
    for j,s in enumerate(SEEDS):
        a,mask,y=m.give(data,np.random.default_rng(s).permutation(pool)[:32])
        for tag in ['basket','combined','random','noise']:
            nets[tag+str(j)]=readnet(n,tag,j)
        for sh,tags in [('',('basket','combined')),('Null',('random','noise'))]:
            keys=[t+str(j) for t in tags]
            v=torch.stack([p for k in keys for p in parts(nets[k],a)],dim=2)
            for name,transform in [('Joint',[[1,0],[1,0],[0,1],[0,1]]),('Split',np.eye(4)),('Receiver',[[1,0],[0,0],[0,1],[0,0]])]:
                if sh and name=='Receiver':continue
                P=torch.as_tensor(transform,dtype=torch.float,device=dev)
                z=v@P
                a1=torch.cat([a.float(),z*8],dim=2)
                w=m.solve(a1,mask,y,z.sum(2)*.5,list(range(a1.shape[2])),128.)
                k=name+sh+'_'+str(s)
                W[k]=w[:width];B[k]={keys[h//2]+str(h%2):b for h,b in enumerate((P@(.5+w[width:]*8)).tolist())}
    delta=torch.stack(list(W.values()),1)
    columns=[k+str(i) for k in nets for i in range(2)]
    beta=torch.tensor([[B[k].get(c,0.) for k in W] for c in columns],device=dev)
    rng=np.random.default_rng(407);out=[]
    for st in range(0,len(ii),64):
        a,mask,y=m.give(data,ii[st:st+64])
        p=torch.stack([v for net in nets.values() for v in parts(net,a)],2)
        z=p@beta+a.float()@delta
        out.append(rank(z,mask,y,torch.tensor(rng.random(mask.shape),device=dev)))
    r=np.vstack(out)
    np.savez_compressed(f'ranks/{n}_stack.npz',names=list(W),rank=r,coef=delta.cpu().numpy(),beta=beta.cpu().numpy(),names_beta=columns)
    print(n,np.round((r[512:]<=10).reshape(-1,5,5).mean((0,1)),4),flush=True)
if __name__=='__main__':
    for n in sys.argv[1:] or NAMES:make(n)
