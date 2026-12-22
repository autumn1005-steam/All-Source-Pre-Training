from external_features import *
def summarize():
    rows=[]
    for n in EX:
        with np.load('extra/ranks/'+n+'.npz') as z:
            q=pd.read_csv('extra/'+n+'.csv');q=q[q.split!='fit'];t=q.split=='test'
            scope=pd.read_csv('extra/cache/'+n+'_scope.csv.gz')
            a=scope[scope['first']]
            assert np.array_equal(a.row[a.available],q.row[t])
            for name,r in zip(z['names'],z['rank'].T):
                assert len(r)==len(q) and (r>0).all() and (r<=q.catalog).all()
                m,s=name.rsplit('_',1);h=r[t]
                rows.append([n,m,s,len(a),len(h),q.ts[t].nunique(),np.mean(h<=10),np.mean((h<=10)/h),sum(h<=10)/len(a)])
    x=pd.DataFrame(rows,columns='target method seed first eligible times H10 RR10 all_H10'.split())
    x.to_csv('external_runs.csv',index=False)
    a=x.drop(columns='seed').groupby(['target','method']).mean().reset_index()
    a.to_csv('external_report.csv',index=False)
    print(a.round(5).to_string(index=False))
if __name__=='__main__':summarize()
