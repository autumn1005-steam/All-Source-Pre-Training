from audit import *
def validate():
    report=[]
    for n in NAMES:
        q,d,ix,u,v,t,dest,vc=source(n)
        m=meta(n);test=t>=t[int(.85*len(t))]
        h=d.groupby(['u','i']).ts.transform('min').to_numpy()
        first=test&(t==h)&(u!=v)
        seen=t>d.groupby('i').ts.transform('min').to_numpy()
        assert np.array_equal(np.flatnonzero(first&seen),m.row[m.split=='test'])
        assert np.array_equal(m.row,q.row[q.split!='fit'])
        assert np.array_equal(m['unique'],~d.duplicated(['u','i','ts']).to_numpy()[m.row])
        mask=np.load(ROOT/'cache'/(n+'.npz'))['ok']
        assert (mask.sum(1)==q.catalog).all() and mask[np.arange(len(ix)),vc[ix]].all()
        for j in np.linspace(0,len(ix)-1,40).astype(int):
            i=ix[j];k=np.searchsorted(t,t[i]);hist=v[:k][u[:k]==u[i]]
            ok=np.isin(dest,v[:k])&~np.isin(dest,hist)&(dest!=u[i])
            assert np.array_equal(ok,mask[j])
            assert len(hist)==q.sender_out[j] and (v[:k]==v[i]).sum()==q.receiver_in[j]
            assert (not (len(hist) or u[i] in v[:k]))==q.cold[j]
        z=m[m.split=='test']
        report.append([n,(test&(u!=v)).sum(),first.sum(),(first&~seen).sum(),len(z),z['unique'].sum(),z.cold.sum(),z.sender_out.between(1,4).sum(),z.receiver_in.between(1,4).sum(),z.ts.nunique(),z.ts.value_counts().max()])
    a=pd.DataFrame(report,columns='domain nonself first unreachable eligible distinct cold short thin timestamps largest'.split())
    print(a.to_string(index=False));print(a.sum(numeric_only=True))
    a.to_csv('checks.csv',index=False)
if __name__=='__main__':validate()
