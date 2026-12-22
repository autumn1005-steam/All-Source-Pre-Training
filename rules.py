from features import *
def run(n):
    q=pd.read_csv('cache/'+n+'.csv');idx=np.flatnonzero(q.split!='fit')
    ok=np.load('cache/'+n+'.npz')['ok'];x=np.load('cache/'+n+'_plus.npy',mmap_mode='r')
    rng=np.random.default_rng(407);out=[]
    for st in range(0,len(idx),128):
        j=idx[st:st+128];ties=rng.random(ok[j].shape);r=np.arange(len(j));p=q.pos.to_numpy()[j]
        s=x[j][:,:,[0,1,3,17,18,26]].copy();s[~ok[j]]=-np.inf
        y=s[r,p];early=ties<ties[r,p,None]
        out.append(1+((s>y[:,None])|((s==y[:,None])&early[:,:,None])).sum(1))
    np.savez_compressed('old/rules_'+n+'.npz',**dict(zip(['Starter','Early','Recent','Shared','Last','Co'],np.vstack(out).T.astype('int16'))))
if __name__=='__main__':
    for n in NAMES:run(n)
