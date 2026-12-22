from walk import *
def meta(n):
    fn=Path('baseline/meta_'+n+'.csv')
    if fn.exists():return pd.read_csv(fn)
    q,d,ix,u,v,t,dest,vc=source(n)
    q=q[q.split!='fit'].copy()
    q['unique']=~d.duplicated(['u','i','ts']).to_numpy()[q.row.to_numpy()]
    q['slot']=np.load(ROOT/'old'/('slots_'+n+'.npy'))
    q.to_csv(fn,index=False)
    return q.reset_index(drop=True)
def read(n):
    d=dict(np.load('baseline/'+n+'.npz'));q=meta(n)
    for tag,prefix in [('main',''),('fixed','fix'),('paired',''),('pilot','pilot'),('dose',''),('stack',''),('guard',''),('small',''),('select','')]:
        f=Path(f'ranks/{n}_{tag}.npz')
        if not f.exists():continue
        with np.load(f) as z:d.update({prefix+k:r for k,r in zip(z['names'],z['rank'].T)})
    return q,d
def check():
    rows=[]
    for n in NAMES:
        q,d=read(n)
        for k,r in d.items():
            a,b=k.rsplit('_',1) if '_' in k else (k,'fixed')
            assert len(r)==len(q) and (r>=1).all() and (r<=q.catalog.to_numpy()).all()
            for group,mask in dict(All=q.row>=0,Distinct=q['unique'],Cold=q.cold,Short=q.sender_out.between(1,4),Warm=q.sender_out>=5,Thin=q.receiver_in.between(1,4)).items():
                j=(mask&(q.split=='test')).to_numpy();w=r[j]
                if len(w):
                    rows.append((n,a,str(b),group,len(w),np.mean(w<=5),np.mean(w<=10),np.mean(w<=20),np.mean((w<=10)/w)))
    z=pd.DataFrame(rows,columns='target method seed cohort n H5 H10 H20 RR10'.split());z.to_csv('runs.csv',index=False)
    a=z.groupby(['method','cohort','target']).mean(numeric_only=True).reset_index()
    a.to_csv('domain.csv',index=False);out=[]
    for (model,seg),v in a.groupby(['method','cohort']):
        if len(v)!=7:continue
        for how in ['macro','micro']:
            out.append([model,seg,how,int(v.n.sum()),*np.average(v.iloc[:,4:],axis=0,weights=None if how=='macro' else v.n)])
    x=pd.DataFrame(out,columns='method cohort mean n H5 H10 H20 RR10'.split());x.to_csv('overall.csv',index=False)
    w=x.query("mean=='macro' and cohort=='All'").set_index('method')[['H10','RR10']].join(x.query("mean=='macro' and cohort=='Distinct'").set_index('method').H10.rename('Dedup')).join(x.query("mean=='micro'").pivot(index='method',columns='cohort',values='H10')[['Cold','Short','Thin','All']])
    print((100*w).sort_values('H10',ascending=False).round(3).to_string())
if __name__=='__main__':check()
