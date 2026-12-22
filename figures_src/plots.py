"""Publication figures. Units are physical points at IEEE column width."""
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, PathPatch, Polygon
from matplotlib.path import Path as Curve
import numpy as np
import pandas as pd
mpl.rcParams.update({'pdf.fonttype':42, 'svg.fonttype':'none','font.sans-serif':['Arial','Liberation Sans','DejaVu Sans'],'font.family':'sans-serif','axes.unicode_minus':True,'lines.solid_capstyle':'butt','svg.hashsalt':'rank-diagnostics-v1'})
base=Path(__file__).resolve().parent
out=base/'figures'
out.mkdir(exist_ok=True)
df=pd.read_csv(base/'data/effects.csv')
ws=pd.read_csv(base/'data/weights.csv')
M=pd.read_csv(base/'data/transitions.csv',index_col=0).to_numpy()
labels=['UCI','Enron','MOOC','Wikipedia','Reddit','LastFM','Contacts','Macro']
ink='#182128'; sub='#424C52'; rule='#B9C3C7'; faint='#D6DDE0'
blue='#155979'; rust='#A64A2C'; teal='#166A68'
def canvas(w,h):
    global fig,ax
    fig=plt.figure(figsize=(w/72,h/72))
    ax=fig.add_axes([0,0,1,1],xlim=(0,w),ylim=(h,0))
    ax.set_axis_off()
def text(x,y,t,size=8,ha='left',color=ink,bold=False,**opts):
    return ax.text(x,y,t,ha=ha,va='center',fontsize=size,color=color,weight='bold' if bold else 'regular',**opts)
def line(x,y,u,v,col=rule,lw=.5,**opts):
    ax.plot([x,u],[y,v],color=col,lw=lw,**opts)
def dot(x,y,c,shape='o',s=3,fill=True,ew=.4):
    ax.plot(x,y,marker=shape,ls='none',mfc=c if fill else 'white',mec=c,mew=ew,ms=s,zorder=5)
def rect(x,y,w,h,c):
    ax.add_patch(Rectangle((x,y),w,h,fc=c,ec='none',zorder=3))
def save(name):
    for ext in ('svg','pdf','png'):
        fig.savefig(out/(name+'.'+ext),dpi=420,facecolor='white')
    fig.savefig(base/(name+'_view.png'),dpi=176,facecolor='white')
    plt.close(fig)
def effect():
    canvas(510,208)
    text(1,6,'a',11,bold=True)
    text(15,6,'Hits@10 difference',9,bold=True)
    text(109,6,'Calibrated (ours) − Paths',8.5,color=sub)
    text(345,6,'b',11,bold=True)
    text(359,6,'Paired source weights',9,bold=True)
    # Shared typography and row order allow the two panels to be read together.
    x=lambda u:95+(u+2)*10.6
    w=lambda u:352+u*130
    def key(u,t,c,shape):
        dot(u,21,c,shape,4.1,shape=='o',.85)
        text(u+6,21,t,7.8)
    key(358,'Compact',blue,'o')
    key(432,'Extended',rust,'^')
    text(1,21,'Target',7.8,color=sub)
    text(81,21,'Queries',7.8,'right',sub)
    text(162,21,'Difference (pp)',7.8,'center',sub)
    text(330,21,'Estimate [95% interval]',7.8,'right',sub)
    for a,b in [(1,332),(345,509)]:
        line(a,29,b,29,ink,.53)
        line(a,169,b,169,ink,.53)
    for i in range(1,7):
        for a,b in [(1,332),(345,509)]:line(a,29+20*i,b,29+20*i,faint,.32,zorder=0)
    for v in range(-2,11,2):
        u=x(v)
        line(u,29,u,169,sub if v==0 else faint,.65 if v==0 else .32,zorder=0)
        line(u,169,u,172,sub,.5)
        text(u,178,str(v).replace('-','−'),7.4,'center',sub)
    for v in [0,.25,.5,.75,1]:
        u=w(v)
        line(u,29,u,169,'#7C858B' if v==.5 else faint,.5,ls=(0,(2,2)) if v==.5 else '-',zorder=0)
        line(u,169,u,172,sub,.5)
        text(u,178,f'{v:g}',7.4,'center',sub)
    for i,row in df.iterrows():
        macro=i==7
        y=195 if macro else 39+20*i
        col=ink if macro else blue if row.gain>=0 else rust
        if macro:
            line(1,186,332,186,rule,.4)
            line(1,204,332,204,ink,.55)
        text(1,y,labels[i],8.35,bold=macro)
        text(81,y,f'{row.n:,}',8,'right',ink if macro else sub,macro)
        a,b,c=map(x,(row.low,row.gain,row.high))
        if macro:
            ax.add_patch(Polygon([[a,y],[b,y-4],[c,y],[b,y+4]],fc=ink,ec=ink,lw=.4))
            line(x(0),187,x(0),203,sub,.65)
        else:
            line(a,y,c,y,col,1)
            for u in (a,c):line(u,y-2.3,u,y+2.3,col,.85)
            dot(b,y,col,'s',3.1,True,.24)
        for u,t in [(257,f'{row.gain:+.2f}'),(330,f'[{row.low:.2f}, {row.high:.2f}]')]:
            text(u,y,t.replace('-','−'),8.05,'right',ink,macro)
        if not macro:
            vals=ws[ws.domain==row.domain].sort_values('seed')
            assert vals.shape[0]==5
            for k,(i2,r) in enumerate(vals.iterrows()):
                v=y+(k-2)*3.42
                u1,u2=w(r.weight1),w(r.weight2)
                line(u1,v,u2,v,'#929FA4',.55)
                dot(u1,v,blue,'o',2.55,True,.2)
                dot(u2,v,rust,'^',2.95,False,.7)
    text(422,195,'Source coefficient',8.2,'center',sub)
    save('evidence')
def flow():
    canvas(248,175)
    bins=['1','2–3','4–5','6–10','>10']
    m=M.copy()
    np.fill_diagonal(m,0)
    left=m.sum(axis=1); right=m.sum(axis=0)
    top=22; gap=7.6
    scale=(130-4*gap)/m.sum()
    x1,x2=47,201
    text(1,6,'Paths',8.7,bold=True)
    text(247,6,'Calibrated (ours)',8.7,'right',bold=True)
    line(1,14,247,14,sub,.5)
    def starts(counts):
        return top+np.arange(5)*gap+scale*(np.cumsum(counts)-counts)
    L,R=starts(left),starts(right)
    def band(a,b,h,col):
        f=(x2-x1)*.44
        path=[(x1,a),(x1+f,a),(x2-f,b),(x2,b),(x2,b+h),(x2-f,b+h),(x1+f,a+h),(x1,a+h),(x1,a)]
        ax.add_patch(PathPatch(Curve(path,[1,4,4,4,2,4,4,4,79]),facecolor=mpl.colors.to_rgba(col,.60),edgecolor=(1,1,1,.85),lw=.21,zorder=1))
    for i,j in sorted(np.ndindex(5,5),key=lambda ij:-m[ij]):
        if i==j:continue
        h=m[i,j]*scale
        a=L[i]+scale*m[i,:j].sum()
        b=R[j]+scale*m[:i,j].sum()
        band(a,b,h,'#27779B' if i>j else '#C26B45')
    for i in range(5):
        for leftside in [True,False]:
            count=(left if leftside else right)[i]
            y=(L if leftside else R)[i]
            rect(x1-3 if leftside else x2,y,3,scale*count,ink)
            mid=y+scale*count/2
            text(1 if leftside else 247,mid,bins[i],7.6,'left' if leftside else 'right',ink,True)
            text(40 if leftside else 208,mid,f'{count:,.0f}',7.15,'right' if leftside else 'left',sub)
    for u,c,t in [(3,'#438BA9',f'Rank improved  {np.tril(m).sum():,.0f}'),(135,'#BF714C',f'Rank fell  {np.triu(m).sum():,.0f}')]:
        rect(u,164,9,5,c)
        text(u+13,166.5,t,7.8)
    save('movement')
if __name__=='__main__':
    effect()
    flow()
