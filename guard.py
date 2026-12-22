from audit import *
from policy import locked
def run():
    logs=[]
    for n in NAMES:
        q,d=read(n);cold=q.cold.to_numpy();te=(q.split=='test').to_numpy()
        slot=q.slot.to_numpy();t=q.ts.to_numpy()
        start=np.searchsorted(t,t)
        out={}
        def specialist(r):
            a=d['Starter']
            wins=((a<=10).astype(int)-(r<=10))*cold
            return np.where(cold&(np.r_[0,wins.cumsum()][start]>0),a,r)
        for s in SEEDS:
            k='_'+str(s)
            ref=None
            for name,challenger in [('Guard','mixture128'),('GuardNull','JointNull'),('GuardSolo','combinedTrust128'),('Protected','Positive'),('ProtectedNull','PositiveNull'),('ProtectedSelect','Select')]:
                R=np.stack([d['Ridge'+k],specialist(d['combinedLocal32'+k]),specialist(d[challenger+k])],1)
                r,b,act,worst,denied=locked(q,R,slot)
                if ref is not None:assert np.array_equal(b,ref)
                ref=b
                out[name+k]=r
                assert worst>=-5
                logs.append([n,s,name,worst,denied,sum((act==2)&te),np.sum(r[te]<=10)-np.sum(b[te]<=10)])
            out['GuardLocal'+k]=ref
        np.savez_compressed('ranks/'+n+'_guard.npz',names=list(out),rank=np.stack(list(out.values()),1))
    pd.DataFrame(logs,columns='domain seed method min_balance_change denied offered net'.split()).to_csv('policy.csv',index=False)
if __name__=='__main__':run()
