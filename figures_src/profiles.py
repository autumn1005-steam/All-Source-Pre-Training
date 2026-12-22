"""Supplementary diagnostic for the complete top-k range, no retraining."""
from plots import *
cache=np.load(base/'data/paired.npz')
curves=pd.read_csv(base/'data/cutoffs.csv')
domains=df.domain.tolist()[:7]
ranks=np.arange(1,11)
def paired(n):
    delta=np.array([100*((cache[n+'_Positive']<=k).astype(float)-(cache[n+'_Plain']<=k)).mean(axis=0) for k in ranks])
    np.testing.assert_allclose(delta.mean(1),curves[curves.domain==n].delta_pp,atol=1e-9)
    return delta
D=np.array([paired(n) for n in domains])
np.savez_compressed(base/'data/cutoff_fits.npz',**dict(zip(domains,D)))
print(np.array([D.min((1,2)),D.max((1,2))]).T)
print(D.mean(0).min(),D.mean(0).max())
canvas(510,284)
ax=plt.gca()
text(1,6,'First-contact ranking across cutoffs',10,bold=True)
line(259,6,275,6,'#93A2AA',.68)
text(279,6,'Paired fit',7.9)
line(327,6,343,6,blue,1.25)
dot(335,6,blue,'o',2.5)
text(347,6,'Five-fit mean',7.9)
line(420,6,436,6,ink,.65,ls=(0,(3,2)))
text(440,6,'No change',7.9)
line(1,16,509,16,ink,.55)
limits=[(-3,3),(-5,10),(0,20),(-2,5),(-1,2),(0,1),(-4,2),(0,3)]
ticks=[[-3,0,3],[-5,0,5,10],[0,10,20],[-2,0,2,4],[-1,0,1,2],[0,.5,1],[-4,-2,0,2],[0,1,2,3]]
text(6,127,'Hits@k difference (percentage points)',8.3,'center',rotation=90)
for i,S in enumerate(list(D)+[D.mean(axis=0)]):
    a,b=limits[i]
    l=33+121*(i%4); t=43+107*(i//4)
    x=lambda k:l+(k-1)*10.9
    y=lambda v:t+70*(b-v)/(b-a)
    text(l+49,t-14,labels[i] if i<7 else 'Macro average',8.6,'center',ink,True)
    for v in ticks[i]:
        if v!=0:line(l,y(v),x(10),y(v),faint,.4)
        text(l-5,y(v),f'{v:g}'.replace('-','−'),7.1,'right',sub)
    line(l,y(0),x(10),y(0),sub,.65,ls=(0,(3,2)))
    for k in [1,3,5,7,10]:
        line(x(k),y(a)+1,x(k),y(a)+3,sub,.45)
        text(x(k),y(a)+8.5,str(k),7.1,'center',sub)
    for z in S.T:ax.plot(x(ranks),y(z),lw=.63,color='#97A6AF',alpha=.85)
    mean=S.mean(1)
    ax.plot(x(ranks),y(mean),color=blue,lw=1.35,marker='o',ms=2.9,mec='white',mew=.33)
text(262,243,'Rank cutoff k',8.3,'center')
line(1,253,509,253,ink,.55)
text(1,262,'Calibrated (ours) minus Paths, before the direction check. Each panel uses its own vertical scale.',8.1)
text(1,275,'Each gray curve follows one seed across all cutoffs. The macro average gives equal weight to each target.',8.1)
save('profiles')
