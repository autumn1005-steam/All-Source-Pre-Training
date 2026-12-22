from features import *
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
mpl.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'svg.fonttype':'none','font.size':8})
ink='#132B45';sl='#47647E';blue='#186DCA';tq='#007F79';ora='#C45B10';vio='#7345B9';red='#B43F4E';grey='#B6C9DB'
names=['UCI','Enron','MOOC','Wikipedia','Reddit','LastFM','Contacts']
colors=[blue,ora,tq,vio,'#CF5171','#73832C','#4B6080'];markers='o^sPDXv'
def chart():
    d=pd.read_csv('routes/projection.csv')
    a=pd.read_csv('routes/domain.csv')
    p=a[a.cohort=='All'].pivot(index='domain',columns='method',values='H10').loc[NAMES]
    fig,ax=plt.subplots(1,2,figsize=(7.14,2.75),gridspec_kw={'wspace':.37})
    for x,title in zip(ax,['(a)  Shared context embeddings','(b)  Source contribution across targets']):
        x.set_title(title,loc='left',color=ink,fontweight='bold',fontsize=8.4,pad=10)
        x.spines[:].set_visible(False);x.tick_params(length=0,colors=sl,labelsize=7)
    for name,k,c,mark in zip(names,NAMES,colors,markers):
        z=d[d.domain==k];ax[0].scatter(z.x,z.y,c=c,marker=mark,s=6,alpha=.52,edgecolors='none')
    ax[0].set(xticks=[],yticks=[])
    ax[0].legend(handles=[Line2D([],[],marker=mark,ls='',color=c,ms=4.4,label=l) for l,c,mark in zip(names,colors,markers)],frameon=False,ncol=4,loc='upper center',bbox_to_anchor=(.5,.025),columnspacing=.65,handletextpad=.14,fontsize=6.7)
    x=ax[1];x.set(yticks=np.arange(7),yticklabels=names,ylim=(6.55,-.55),xlim=(-1,4.2),xticks=np.arange(-1,5))
    x.axvline(0,lw=.95,c=sl)
    x.grid(axis='x',c=grey,lw=.45,alpha=.6)
    for i,(k,c,lab,mark) in enumerate([('OrdercombinedLocal128',blue,'vs. local','o'),('OrderPositiveNull',ora,'vs. shuffled','D')]):
        h=100*(p.OrderPositive-p[k]);y=np.arange(7)+(i-.5)*.26
        x.hlines(y,0,h,color=c,lw=1.1,alpha=.62)
        x.scatter(h,y,s=20,marker=mark,c=c,edgecolors='white',lw=.45,label=lab,zorder=3)
    x.legend(loc='upper center',bbox_to_anchor=(.5,-.13),ncol=2,frameon=False,fontsize=7,handletextpad=.05)
    x.text(.97,.04,'Δ Hits@10 (pp)',transform=x.transAxes,ha='right',color=sl,fontsize=7)
    for ext in ['png','pdf','svg']:fig.savefig('figures/transfer.'+ext,bbox_inches='tight',pad_inches=.045,dpi=220)
if __name__=='__main__':chart()
