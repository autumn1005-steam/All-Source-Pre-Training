from pathlib import Path
import numpy as np,pandas as pd
here=Path(__file__).resolve().parent
D=np.load(here/'inputs.npz')
rows=[];three=[]
for n in [s.split('_')[0] for s in D.files if s.endswith('_meta')]:
    t,slot,cold,sender,rec,te,catalog,distinct,start=D[n+'_meta'].T
    te=te==1
    for c,mask in [('all',te),('cold',cold==1),('zero',sender==0),('short',(sender>=1)&(sender<=4)),('established',sender>=5),('rare',rec<=4),('distinct',distinct==1)]:
        r=D[n+'_ranks'][te&mask]
        a,l,b=[r[:,:,z]<=10 for z in (3,2,4)]
        e=r[:,:,7]<=10
        three.append([n,c,len(r),(a&~b&~l&~e).sum()/5,(~a&b&l&e).sum()/5])
        W=(a&~b&~l).sum(1)
        L=(~a&b&l).sum(1)
        for side,events in [('W',W),('L',L)]:
            rows.append([n,c,side,len(r),events.sum()/5,*np.bincount(events,minlength=6)])
q=pd.DataFrame(rows,columns='network cohort type n mean r0 r1 r2 r3 r4 r5'.split())
q.to_csv(here/'stability.csv',index=False)
a=q.groupby(['cohort','type']).sum(numeric_only=True)
print(a)
print(q[q.cohort=='all'].to_string(index=False))
print(q[q.cohort=='cold'].groupby(['network','type']).sum(numeric_only=True))

extra=pd.DataFrame(three,columns='network cohort n recover loss'.split())
extra.to_csv(here/'three.csv',index=False)
print(extra.groupby('cohort').sum(numeric_only=True))
print(extra[extra.cohort=='all'])
