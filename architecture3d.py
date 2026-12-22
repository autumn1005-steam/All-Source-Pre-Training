import numpy as np,matplotlib as mpl,matplotlib.pyplot as plt
from matplotlib.patches import Polygon,Rectangle,Circle,FancyArrowPatch,Ellipse,FancyBboxPatch,Arc
from matplotlib.colors import to_rgb
from pathlib import Path
mpl.rcParams.update({'font.family':'DejaVu Sans','mathtext.fontset':'stix','pdf.fonttype':42,'svg.fonttype':'none'})
ink='#132B45';sl='#47647E';blue='#186DCA';tq='#007F79';ora='#C45B10';vio='#7345B9';red='#B43F4E';grey='#B6C9DB'
def mix(c,f):return tuple(1-(1-np.array(to_rgb(c)))*f)
fig=plt.figure(figsize=(14,8.52));ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,1120),ylim=(682,0));ax.axis('off')
def text(x,y,s,c=ink,k=14,wt='normal',a='center'):
    ax.text(x,y,s,c=c,ha=a,va='center',fontsize=k,weight=wt,zorder=15)
def poly(pts,c,face,lw=.85,z=2):
    ax.add_patch(Polygon(pts,closed=True,fc=face,ec=c,lw=lw,joinstyle='round',zorder=z))
def line(pts,c=sl,w=1.3,ls='-',z=3):
    ax.plot(*zip(*pts),c=c,lw=w,ls=ls,solid_capstyle='round',zorder=z)
def arrow(pts,c=sl,w=1.35,ls='-',z=4):
    if len(pts)>2:line(pts[:-1],c,w,ls,z)
    ax.add_patch(FancyArrowPatch(pts[-2],pts[-1],arrowstyle='-|>',lw=w,color=c,mutation_scale=11,shrinkA=.05,shrinkB=0,linestyle=ls,zorder=z))
def chip(x,y,w,h,c,s,k=13):
    ax.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle="round,pad=0.1,rounding_size=5",ec=mix(c,.68),fc=mix(c,.065),lw=1))
    text(x,y,s,c,k,'bold')
def head(x,y,n,title,c):
    text(x,y,'('+n+')',c,17,'bold','left');text(x+38,y,title,ink,16,'bold','left')
    line([(x,y+19),(x+530,y+19)],mix(c,.56),1.15)
def node(x,y,c,r=6,s='',z=7):
    ax.add_patch(Circle((x+1.2,y+1.8),r,fc=mix(c,.36),ec='none',zorder=z))
    ax.add_patch(Circle((x,y),r,fc=mix(c,.9),ec='white',lw=.9,zorder=z+.1))
    if s:text(x,y,s,'white',14,'bold')
    else:ax.add_patch(Circle((x-r*.25,y-r*.31),r*.36,fc=mix(c,.48),ec='none',zorder=z+.2))
def cube(x,y,w,h,dep,c,cols=4,rows=6,lay=3):
    dx,dy=dep,-dep*.64
    for a in range(lay):
        for i in range(cols):
            X=x+w*i/cols+a*dx/lay;Y=y+a*dy/lay
            poly([(X,Y),(X+w/cols,Y),(X+w/cols+dx/lay,Y+dy/lay),(X+dx/lay,Y+dy/lay)],'white',mix(c,.31+.045*a),.58)
        for j in range(rows):
            X=x+w+a*dx/lay;Y=y+j*h/rows+a*dy/lay
            poly([(X,Y),(X+dx/lay,Y+dy/lay),(X+dx/lay,Y+dy/lay+h/rows),(X,Y+h/rows)],'white',mix(c,.59+.04*a),.55)
    for i in range(cols):
        for j in range(rows):
            ax.add_patch(Rectangle((x+w*i/cols,y+h*j/rows),w/cols,h/rows,ec='white',lw=.7,fc=mix(c,.14+.075*((i*3+j*5+i*j)%8)),zorder=3))
    for pts in [[(x,y),(x+dx,y+dy),(x+w+dx,y+dy),(x+w+dx,y+h+dy),(x+w,y+h),(x,y+h),(x,y)],[(x,y),(x+w,y),(x+w+dx,y+dy)],[(x+w,y),(x+w,y+h)]]:line(pts,mix(c,.8),.85,'-',4)
def circle(x,y,c,s):
    ax.add_patch(Circle((x,y),12,ec=c,lw=1.2,fc='white',zorder=5));text(x,y,s,c,17)
def graph(x,y,g):
    pts=[(x-90,y+6),(x-18,y-30),(x+90,y-6),(x+18,y+30)]
    poly(pts+[ (x+18,y+35),(x-90,y+11)],mix(blue,.4),mix(blue,.22),.85,2)
    poly(pts,mix(blue,.55),mix(blue,.048),1,3)
    p=np.array([(-55,3),(-33,-11),(-13,9),(10,-10),(28,10),(54,-4),(-6,-20)])+[x,y]
    links=[(0,1),(0,2),(2,4),(3,5),(1,6),(6,3)]+[[],[(1,2),(2,3)],[(1,2),(2,3),(3,4),(4,5)]][g]
    for a,b in links:line([p[a],p[b]],sl if a!=2 else tq,1.2,z=5)
    for i,(a,b) in enumerate(p):node(a,b,[blue,blue,tq,ora,ora,tq,blue][i],5.3)
head(9,20,'a','From event history to candidate features',blue)
for j in range(3):
    graph(110,92+j*76,j)
    text(9,77+j*76,[r'$t_1$',r'$t_2$',r'$t_3$'][j],blue,14,a='left')
for dx,dy in [(-55,3),(28,10),(54,-4)]:
    for i in range(2):line([(110+dx,99+dy+i*76),(110+dx,161+dy+i*76)],mix(sl,.7),1,'--',5)
text(107,302,r'Closed times  $\tau < t$',sl,13)
arrow([(205,166),(241,166)],blue)
cube(253,111,64,113,25,blue,6,8);text(296,71,'Paths',blue,14,'bold')
text(294,248,r'$N\times54$',blue,16)
text(367,166,'+',ink,19)
cube(393,106,46,50,15,ora,4,4);text(421,71,'Sets',ora,14,'bold')
cube(462,106,53,50,15,tq,5,4);text(490,71,'Time',tq,14,'bold')
text(421,177,'24',ora,14);text(493,177,'33',tq,14)
cube(407,211,42,42,14,vio,4,4);text(496,216,'Walks',vio,13,'bold');text(496,241,'12',vio)
line([(252,269),(252,277),(532,277),(532,269)],sl,1.1)
text(392,302,r'$N$ candidates  ·  78 or 123 features',ink,13)
head(578,20,'b','Two frozen source encoders',tq)
def mlp(x,y,c):
    for i,(a,b) in enumerate([(5,4),(4,3)]):
        for r in np.linspace(-21,21,a):
            for p in np.linspace(-18,18,b):line([(x+35*i,y+r),(x+35*(i+1),y+p)],mix(c,.37),.75)
    for i,count in enumerate([5,4,3]):
        h=[21,18,18][i]
        for r in np.linspace(-h,h,count):node(x+i*35,y+r,c,4.4)
for j,c in enumerate([ora,tq]):
    y=103+j*150
    cube(588,y-25,42+j*12,65,16,c,4+j,5,2)
    text(619,y+56,['Compact','Extended'][j],c,13,'bold')
    text(619,y-51,[r'$2\times78$',r'$2\times123$'][j],c,15)
    line([(649+j*12,y),(692,y)],c)
    for h in [-29,29]:arrow([(692,y),(692,y+h),(723 if h<0 else 743,y+h)],c)
    chip(793,y-29,135,36,c,'Receiver · 32',12.5)
    mlp(750,y+29,c)
    text(799,y+63,'Context · 64, 32',sl,12.2)
    arrow([(828,y+29),(877,y+29)],c)
    circle(890,y+29,c,r'$\times$');text(889,y+6,r'$m$',sl,14)
    arrow([(902,y+29),(950,y+29),(950,y+13)],c)
    arrow([(862,y-29),(950,y-29),(950,y-13)],c)
    circle(950,y,c,'+');arrow([(963,y),(1011,y)],c)
    cube(1016,y-28,19,62,9,c,1,6,1)
    text(1071,y,r'$f_'+str(j+1)+'$',c,19)
line([(580,183),(1108,183)],grey,.9,':')
head(9,355,'c','Target calibration and sender history',vio)
for y,c,l in [(428,ora,r'$f_1$'),(488,tq,r'$f_2$'),(548,blue,r'$\phi$')]:
    text(25,y,l,c,17);cube(48,y-13,67,30,10,c,6,2,2)
    arrow([(128,y),(154,y)],c);chip(181,y,50,32,c,{428:r'$\beta_1$',488:r'$\beta_2$',548:r'$\delta$'}[y],16)
    if y!=488:arrow([(207,y),(244,y),(244,488+np.sign(y-488)*14)],c)
    else:arrow([(207,y),(230,y)],c)
circle(244,488,vio,r'$\Sigma$')
arrow([(257,488),(282,488)],vio)
cube(286,457,20,68,9,vio,1,6,1);text(298,433,r'$s$',vio,16)
line([(337,396),(337,655)],grey,.9,':')
chip(162,618,244,41,vio,'32 target first contacts',13)
arrow([(181,597),(181,566)],vio,1.3,'--')
text(162,657,r'Joint update of $\delta,\,\beta_1,\,\beta_2\geq 0$'.replace(r'\delta,\,\beta_1,\,\beta_2\geq 0',r'\delta$ and $\beta\geq0'),sl,12.4)
text(440,411,'Entry profile',vio,14,'bold')
for i,scale in enumerate([.28,.56,1.,.43,.25,.76,.49]):
    x=366+i*22;h=55*scale
    cube(x,489-h,13,h,5,vio,1,1,1)
line([(361,492),(522,492)],sl,.9)
text(441,517,'No prior sends?',ink,13,'bold')
arrow([(440,534),(440,553)],vio)
chip(440,577,165,42,vio,'Stage adjustment',12.3)
text(440,624,'Use the calibrated',sl,12.2);text(440,645,'score otherwise',sl,12.2)
head(578,355,'d','Checking a proposed direction',blue)
text(714,410,'Historical path',sl,13,'bold')
for x,y,s,c in [(608,501,'$v$',ora),(712,451,'$w$',tq),(814,501,'$u$',blue)]:node(x,y,c,16,s)
arrow([(624,493),(696,459)],tq,1.7);arrow([(728,459),(798,493)],tq,1.7)
arrow([(796,501),(627,501)],red,1.55,'--')
text(711,526,r'Proposed $u\rightarrow v$',red,13)
text(707,565,'Would close a cycle',ink,12.8,'bold')
text(707,591,'in an acyclic prefix',sl,12.5)
line([(841,395),(841,610)],grey,.9,':')
for j,x in enumerate([900,1057]):
    text(x,410,['Score','Final'][j],sl,13,'bold')
    for i,s in enumerate([['a','v','b','c','d'],['a','b','c','d','v']][j]):
        y=446+35*i
        c=ora if s=='v' else blue
        chip(x,y,74,26,c,'$'+s+'$',14)
        if not j:
            target=[0,4,1,2,3][i]
            arrow([(940,y),(1017,446+35*target)],c,1.7 if s=='v' else 1.15)
line([(579,616),(1106,616)],grey,1)
text(842,644,'All candidates retained  ·  order within each tier preserved',ink,12.6)
for ext in ['pdf','png','svg']:
    fig.savefig('figures/volume.'+ext,dpi=160,facecolor='white')
