from features import *
from external_features import EX
out=Path('routes')
def unpack(fn,key='rank'):
    with np.load(fn) as z:return dict(zip(z['names'],z[key].T))
def read(n,partial=False):
    if n in NAMES:
        q=pd.read_csv(f'baseline/meta_{n}.csv')
        d=dict(np.load(f'baseline/{n}.npz'))
        for tag in ['select','paired']:
            d.update(unpack(f'ranks/{n}_{tag}.npz'))
        d={k:v for k,v in d.items() if k.rsplit('_',1)[0] in ['Plain','combinedLocal32','combinedLocal128','Positive','PositiveNull']}
        for tag in ['intact','source0']:d.update(unpack(out/f'{n}_{tag}.npz'))
    else:
        q=pd.read_csv(f'extra/{n}.csv');q=q[q.split!='fit'].reset_index(drop=True)
        d=unpack(f'extra/ranks/{n}.npz')
    if n=='Contacts':
        c=unpack(out/'Contacts_rank.npz')
        raw=unpack(out/'Contacts_rank.npz','raw')
        c={k:v for k,v in c.items() if not k.startswith('Plain_')}
        for k in c:assert np.array_equal(raw[k],d[k])
    else:c={k:v for k,v in d.items() if k.rsplit('_',1)[0] in ['combinedLocal32','combinedLocal128','Positive','PositiveNull']}
    d.update({'Order'+k:v for k,v in c.items()})
    fp=out/f'{n}_fusion.npz'
    if fp.exists():
        d.update(unpack(fp));d.update({'Raw'+k:v for k,v in unpack(fp,'raw').items()})
        for pre in ['','Raw']:
            for base,k,tag in [('Positive','Main','ColdGate'),('PositiveNull','Null','ColdNull'),('combinedLocal32','Local32','ColdLocal32'),('combinedLocal128','Local','ColdLocal')]:
                for seed in SEEDS:
                    suf='_'+str(seed)
                    d[pre+tag+suf]=np.where((q.sender_out==0).to_numpy(),d[pre+k+suf],d[('Order' if pre=='' else '')+base+suf])
    elif not partial:raise RuntimeError('missing '+n)
    return q,{k:np.stack([d[k+'_'+str(s)] for s in SEEDS],1) for k in dict.fromkeys(k.rsplit('_',1)[0] for k in d)}
def compare(partial=False):
    rows=[];details=[];rng=np.random.default_rng(221);boot=[];deltas=[]
    pairs=[('OrderPositive',k) for k in ['Positive','OrdercombinedLocal32','OrdercombinedLocal128','OrderPositiveNull']]+[(k,'Positive') for k in ['JointRoute','Sender','Pair','Latent','Hybrid','Union','Separate','Evidence','Consensus','Blend']]+[('Main',k) for k in ['OrderPositive','Positive','Local','Local32','Null','Learn','Bias']]+[('RawMain','Positive'),('RawMain','RawLocal32'),('RawMain','RawNull')]
    pairs+=[('ColdGate',k) for k in ['Positive','OrderPositive','ColdNull','ColdLocal','ColdLocal32','Main']]+[('RawColdGate','Positive')]
    for n in NAMES+EX:
        q,d=read(n,partial)
        t=(q.split=='test').to_numpy()
        cohort={'All':t,'Cold':t&q.cold,'Short':t&q.sender_out.between(1,4),'Thin':t&q.receiver_in.between(1,4)}
        if n in NAMES:cohort['Distinct']=t&q['unique']
        for k,r in d.items():
            assert len(q)==len(r) and ((1<=r)&(r<=q.catalog.to_numpy()[:,None])).all()
            for c,valid in cohort.items():
                h=r[valid]
                if not len(h):continue
                ys=np.stack([(h<=5).mean(0),(h<=10).mean(0),(h<=20).mean(0),((h<=10)/h).mean(0)],1)
                for j,seed in enumerate(SEEDS):rows.append([n,k,c,seed,len(h),*ys[j]])
        if n not in NAMES or partial:continue
        _,ix=np.unique(q.ts[t],return_inverse=True);block=ix*32//(ix.max()+1)
        sel=rng.integers(0,32,(5000,32));count=np.bincount(block,minlength=32)
        tbl=[]
        for k,base in pairs:
            a,b=d[k][t],d[base][t]
            for met in ['H10','RR10']:
                fn=lambda x:(x<=10)/(x if met=='RR10' else 1.)
                diff=fn(a)-fn(b)
                tbl.append(np.bincount(block,weights=diff.mean(1),minlength=32))
                for j,s in enumerate(SEEDS):
                    v=diff[:,j];details.append([n,k,base,met,s,v.mean(),(v>0).sum(),(v<0).sum()])
        boot.append(np.stack(tbl,1)[sel].sum(1)/count[sel].sum(1)[:,None])
    a=pd.DataFrame(rows,columns='domain method cohort seed count H5 H10 H20 RR10'.split())
    x=a.groupby(['domain','method','cohort']).mean(numeric_only=True).drop(columns='seed').reset_index()
    main=x[x.domain.isin(NAMES)]
    table=[]
    for k,f in main.groupby('method'):
        line=[k]
        for c in ['All','Distinct','Cold','Short','Thin']:
            y=f[f.cohort==c]
            assert len(y)==7,(k,c)
            line.extend(np.average(y[['H10','RR10']],axis=0,weights=y['count'] if c in ['Cold','Short','Thin'] else None))
        table.append(line)
    z=pd.DataFrame(table,columns='method H10 RR10 dedup dedupRR Cold ColdRR Short ShortRR Thin ThinRR'.split()).set_index('method').sort_values('H10',ascending=False)
    print((100*z[['H10','RR10','dedup','Cold','Short','Thin']]).round(3).to_string())
    if partial:return
    z.to_csv(out/'summary.csv');a.to_csv(out/'runs.csv',index=False);x.to_csv(out/'domain.csv',index=False)
    p=pd.DataFrame(details,columns='domain method control metric seed delta win loss'.split());p.to_csv(out/'diff.csv',index=False)
    b=np.mean(boot,axis=0)
    for i,(k,h) in enumerate(pairs):
        for j,met in enumerate(['H10','RR10']):
            v=p[(p.method==k)&(p.control==h)&(p.metric==met)];m=v.groupby('domain').delta.mean()
            loo=(m.sum()-m)/6
            deltas.append([k,h,met,m.mean(),*np.quantile(b[:,i*2+j],[.025,.975]),loo.min(),loo.max(),sum(m>0),sum(v.delta>0),v.win.sum()/5,v.loss.sum()/5])
    pd.DataFrame(deltas,columns='method control metric delta low high omit_min omit_max wins runs found lost'.split()).to_csv(out/'effects.csv',index=False)
if __name__=='__main__':compare('partial' in sys.argv)
