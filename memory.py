from walk import *
from external_features import EX
from concurrent.futures import ProcessPoolExecutor
def memory(n):
    root=ROOT if n in NAMES else Path('extra')
    d=pd.read_csv(root/'data'/('ml_'+n+'.csv'),usecols=['u','i','ts'])
    q=pd.read_csv(root/'cache'/(n+'.csv'));idx=q.row.to_numpy()
    t=d.ts.to_numpy();u=d.u.to_numpy(int);v=d.i.to_numpy(int)
    dest,vc=np.unique(v,return_inverse=True);M=len(dest)
    st=np.searchsorted(t,t)
    depth=d.groupby('u').cumcount().to_numpy()-d.groupby(['u','ts']).cumcount().to_numpy()
    stage=np.digitize(depth,[1,2,3,4,5,8,16,32,64,128,256,512,1024,2048,4096])
    assert np.array_equal(q.sender_out,depth[idx])
    novel=~d.duplicated(['u','i']).to_numpy()
    # Within a tied sender event count a new destination once, and use only closed sets.
    g=d.groupby(['u','ts'],sort=False);gid=g.ngroup().to_numpy()
    gsize=np.bincount(gid,weights=novel)
    ords=d.assign(b=novel.astype(int)).groupby('u').b.cumsum().to_numpy()-d.assign(b=novel.astype(int)).groupby(['u','ts']).b.cumsum().to_numpy()
    novstage=np.digitize(ords,[1,2,3,4,5,8,16,32,64,128,256,512,1024,2048,4096])
    h=(t//3600).astype(int)%24
    M0=np.zeros((16,M));M1=M0.copy();R=M0.copy();H=np.zeros((24,M));J=np.zeros(M)
    total=np.zeros(M);start=0
    result=np.lib.format.open_memmap('routes/'+n+'_mem.npy','w+',dtype='f',shape=(len(q),M,6))
    rows=np.flatnonzero(novel)
    def lift(a,p,k):
        return np.log((a+k*p)/(p*(a.sum()+k))).clip(-4,4)
    for j,i in enumerate(idx):
        r=st[i]
        if r>start:
            a,b,c,e=np.searchsorted(rows,[start,r,st[max(0,start-20000)],st[max(0,r-20000)]])
            z=rows[a:b];l=rows[c:e]
            for mass,keys in [(M0,stage),(M1,novstage),(H,h),(R,stage)]:
                np.add.at(mass,(keys[z],vc[z]),1)
            np.add.at(R,(stage[l],vc[l]),-1)
            np.add.at(total,vc[z],1);np.add.at(J,vc[z],1);np.add.at(J,vc[l],-1)
            start=r
        p=(total+.5)/(total.sum()+.5*M)
        # Restrict the smoothing base to receivers in the observed prefix.
        p= p / p[total>0].sum()
        f=M0[stage[i]];a=M1[novstage[i]];w=R[stage[i]]
        hour=H[[(h[i]+k)%24 for k in [-1,0,1]]].sum(0)
        result[j]=np.stack([lift(f,p,64),lift(a,p,64),lift(w,p,64),lift(hour,p,256),lift(J,p,256),np.log1p(a)],1)
    result.flush()
    print(n,'memory ready',flush=True)
if __name__=='__main__':
    Path('routes').mkdir(exist_ok=True)
    with ProcessPoolExecutor(3) as ex:list(ex.map(memory,sys.argv[1:] or NAMES+EX))
