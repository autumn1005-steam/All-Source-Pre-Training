from routing_audit import *
from policy import locked
from scipy.stats import rankdata
groups=[('Historical scores',[('Popularity','Volume'),('Recency','Recency'),('Recent100','Recent 100'),('Transition','Transitions'),('CoAdopt','Co-adoption'),('Walk','Short walk')]),('Prefix models',[('Cosine','Item cosine'),('EASE','EASE'),('BPR','BPR-MF'),('LightGCN','LightGCN')]),('Rank learning',[('DonorTree','Source trees'),('LocalTree','Local trees'),('OrdercombinedLocal32',r'Local 32'),('OrdercombinedLocal128',r'Local 128'),('OrderPositiveNull','Shuffled'),('OrderPositive','Calibrated')]),('Stage memory',[('Local','Memory local'),('Null','Memory shuffled'),('Main','Memory full'),('ColdGate','Entry only')])]
def compute():
    rows=[];log=[]
    for n in NAMES+EX:
        q,d=read(n);t=(q.split=='test').to_numpy()
        for suffix in ['base','trees']:
            for flag,key in [('','rank'),('Raw','raw')]:
                x=unpack(out/f'{n}_{suffix}.npz',key)
                for name in sorted(set(k.split('_')[0] for k in x)):
                    d[flag+name]=x[name][:,None] if name in x else np.stack([x[name+'_'+str(s)] for s in SEEDS],1)
        if n in NAMES:
            d.update({k:np.zeros_like(d['Positive']) for k in ['Safe','SafeNull','SafeLocal']})
            for j,s in enumerate(SEEDS):
                for candidate,name in [('ColdGate','Safe'),('ColdNull','SafeNull')]:
                    R=np.stack([d[k][:,j] for k in ['ColdLocal','ColdLocal32',candidate]],1)
                    r,b,act,worst,denied=locked(q,R,q.slot.to_numpy())
                    assert worst>=-5
                    d[name][:,j]=r
                    if name=='Safe':d['SafeLocal'][:,j]=b
                    else:assert np.array_equal(d['SafeLocal'][:,j],b)
                    log.append([n,s,name,worst,denied,sum((act==2)&t),sum(r[t]<=10)-sum(b[t]<=10)])
        for name,r in d.items():
            assert ((r>0)&(r<=q.catalog.to_numpy()[:,None])).all()
            for cohort,idx in [('All',t),('Cold',t&q.cold),('Short',t&q.sender_out.between(1,4)),('Rare',t&q.receiver_in.between(1,4))]:
                w=r[idx]
                if not len(w):continue
                for j,z in enumerate(w.T):
                    rows.append([n,name,cohort,SEEDS[j] if r.shape[1]==5 else -1,len(z),np.mean(z<=5),np.mean(z<=10),np.mean(z<=20),np.mean((z<=10)/z)])
    p=pd.DataFrame(rows,columns='domain method cohort seed n H5 H10 H20 RR10'.split());p.to_csv(out/'benchmark_runs.csv',index=False)
    pd.DataFrame(log,columns='domain seed method worst denied used net'.split()).to_csv(out/'online.csv',index=False)
    f=p.groupby(['domain','method','cohort']).mean(numeric_only=True).drop(columns='seed').reset_index();f.to_csv(out/'benchmark_domain.csv',index=False)
    x=p[(p.cohort=='All')&p.domain.isin(NAMES)].groupby(['method','seed'])[['H5','H10','H20','RR10']].mean()
    g=x.groupby(level=0).mean();g['sdH']=x.H10.groupby(level=0).std();g['sdRR']=x.RR10.groupby(level=0).std()
    for cohort in ['Cold','Short','Rare']:
        for k,b in f[(f.cohort==cohort)&f.domain.isin(NAMES)].groupby('method'):
            g.loc[k,cohort]=np.average(b.H10,weights=b.n)
    g.to_csv(out/'benchmark.csv')
    print((g.loc[[k for _,pairs in groups for k,l in pairs]+['Safe','SafeNull','SafeLocal']]*100).round(3).to_string())
    y=f[f.cohort=='All'].pivot(index='method',columns='domain',values='H10')
    lines=[]
    keys=[k for _,pairs in groups for k,l in pairs]
    mat=y.loc[keys,NAMES]*100
    mat['Mean']=100*g.H10;mat['RR']=g.RR10
    mat['Rank']=rankdata(-mat[NAMES].values,method='average',axis=0).mean(1)
    mat.to_csv(out/'leaderboard.csv')
    for block,pairs in groups:
        if lines:lines.append(r'\midrule')
        for k,l in pairs:
            cells=[l]
            for col in mat.columns:
                a=mat.loc[k,col];v=f'{a:.4f}' if col=='RR' else f'{a:.3f}' if col=='Mean' else f'{a:.2f}'
                rank=rankdata(mat[col] if col=='Rank' else -mat[col],method='min')[keys.index(k)]
                if rank==1:v=r'\textbf{'+v+'}'
                elif rank==2:v=r'\underline{'+v+'}'
                cells.append(v)
            lines.append('&'.join(cells)+r'\\')
    Path('routes/rows.tex').write_text('\n'.join(lines),encoding='utf8')
if __name__=='__main__':compute()
