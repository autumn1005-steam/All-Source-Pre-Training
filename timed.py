from walk import *
TIME=['starts_ratio','recent_starts','early_share','recent_first','activity10000','first10000','share10000','pulse','adopter_pulse','interval','exposure','last_gap','period','flux','social','last_inc','newness','starter_mass']
COND=['stage','stage_ratio','adjstage','first_stage','session','joint','close','after','skipstep','skipshare','skiplatest','clock','lifespan','fresh_peer','context']
def profiles(n):
    tic=time.time();q,d,ix,u,v,t,dest,vc=source(n);N=max(u.max(),v.max())+1
    M=len(dest);L=len(t);rows=np.arange(L);st=np.searchsorted(t,t)
    zero=d.groupby('u').cumcount().to_numpy()-d.groupby(['u','ts']).cumcount().to_numpy()
    first=(t==d.groupby(['u','i']).ts.transform('min').to_numpy())
    freq=np.digitize(zero,[1,3,8,25,100,500])
    # At each sender's first-adoption timestamp, retain a whole previous basket of novel destinations.
    a=d.loc[first,['u','ts','i']].copy()
    a['k']=a.groupby(['u','ts'],sort=False).ngroup()
    sz=np.bincount(a.k.to_numpy());starts=np.cumsum(sz)-sz
    g=a.groupby('k',sort=False).u.first();lag=g.groupby(g).apply(lambda s:pd.Series(s.index,index=s.index).shift(fill_value=-1)).droplevel(0).reindex(g.index).to_numpy(int)
    pre=lag[a.k.to_numpy()];deg=np.r_[sz,0][pre]
    row=np.repeat(rows[first],deg);ofs=np.arange(len(row))-np.repeat(np.cumsum(deg)-deg,deg)
    ref=vc[rows[first][np.argsort(a.k.to_numpy(),kind='stable')[starts[np.repeat(pre,deg)]+ofs]]]
    ptr=np.searchsorted(row,np.arange(L+1))
    b=np.lib.format.open_memmap('temp/'+n+'_time.npy','w+',dtype='float32',shape=(len(ix),M,len(TIME)+len(COND)))
    mat=np.zeros((N,M),np.int32)-1
    hops=np.zeros((M,M),np.int32);latest=hops.copy()-1;tt=np.zeros((7,M),np.int32);cohort=tt.copy()
    counts=np.zeros(M,int);new=counts.copy();wk=counts.copy();wknew=counts.copy();wkzero=counts.copy()
    begin=np.full(M,L,int);last=np.full(M,-1,int);prev=last.copy();born=np.full(N,L,int);lastany=np.full(N,-1,int)
    # Clocks relative to the observed day and stage of the sender
    hourly=np.zeros((24,M),int)
    hr=(t//3600).astype(int)%24
    seen=np.zeros(N,int);short=np.zeros(M,int);sends=np.zeros(N,int);recent=np.zeros(M,int)
    lastfresh=np.full(N,-1,int)
    lo=0
    for j,i in enumerate(ix):
        r=st[i];s=u[i];k=freq[i]
        if r>lo:
            idx=rows[lo:r];c=vc[idx];f=first[idx];tm=st[idx];src=u[idx]
            l1=st[max(0,lo-10000)];l2=st[max(0,r-10000)]
            old=rows[l1:l2]
            np.add.at(wk,c,1);np.add.at(wk,vc[old],-1)
            np.add.at(wknew,c[f],1);np.add.at(wknew,vc[old[first[old]]],-1)
            np.add.at(wkzero,c[zero[idx]==0],1);np.add.at(wkzero,vc[old[zero[old]==0]],-1)
            l1=st[max(0,lo-256)];l2=st[max(0,r-256)]
            np.add.at(short,c,1);np.add.at(short,vc[l1:l2],-1)
            np.add.at(recent,c[f],1);np.add.at(recent,vc[l1:l2][first[l1:l2]],-1)
            np.add.at(counts,c,1);np.add.at(new,c[f],1)
            np.add.at(hourly,(hr[idx],c),1)
            np.add.at(tt,(freq[idx],c),1);np.add.at(cohort,(freq[idx[f]],c[f]),1)
            np.minimum.at(begin,c,tm);np.minimum.at(born,src,tm);np.minimum.at(born,v[idx],tm)
            np.maximum.at(lastany,src,tm);np.maximum.at(lastany,v[idx],tm)
            np.maximum.at(lastfresh,src[f],tm[f])
            np.add.at(seen,src[f],1);np.add.at(sends,src,1)
            before=last.copy()
            np.maximum.at(last,c,tm)
            prev=np.where(before<last,before,prev)
            smaller=tm<last[c];np.maximum.at(prev,c[smaller],tm[smaller])
            np.maximum.at(mat,(src[f],c[f]),tm[f])
            sl=slice(ptr[lo],ptr[r]);pairs=ref[sl],vc[row[sl]]
            np.add.at(hops,pairs,1);np.maximum.at(latest,pairs,st[row[sl]])
            lo=r
        x=b[j];x[:]=0
        def rec(z):return np.where(z<0,0,10/np.log2(2+r-z))
        age=np.maximum(0,t[i]-t[np.maximum(0,last)])
        gap=t[np.maximum(0,last)]-t[np.maximum(0,prev)]
        lifetime=np.maximum(0,t[i]-t[np.minimum(begin,i)])
        rate=((wk+1)/(counts+1));isnew=cohort[0]
        hour=hourly[[(hr[i]+d)%24 for d in [-1,0,1]]].sum(0)
        f0=tt[0]
        x[:,:18]=np.column_stack([np.log1p(100*f0/(new+1)),np.log1p(wkzero),np.log1p(50*tt[:2].sum(0)/(counts+1)),np.log1p(recent),
            np.log1p(wk),np.log1p(wknew),np.log1p(30*rate),np.log1p(100*short/(wk+1)),np.log1p(100*recent/(wknew+1)),
            np.where(prev<0,0,np.log1p(gap)*.25),np.log1p(lifetime)*.25,np.log1p(age)*.25,np.log1p(20*hour/(counts+1)),
            np.log1p(100*new/(r-begin).clip(min=1)),np.log1p(sends[dest]),rec(lastany[dest]),np.log1p(100*wknew/(wk+1)),np.log1p(1000*f0/(f0.sum()+1))])
        same=tt[k];near=tt[max(0,k-1):k+2].sum(0)
        x[:,18:22]=np.column_stack([np.log1p(same),np.log1p(20*same/(counts+1)),np.log1p(near),np.log1p(cohort[k])])
        if born[s]<r:
            z=np.abs(begin-born[s])
            x[:,30]=10/np.log2(2+z)
            x[:,31]=np.log1p(np.abs(t[i]-t[born[s]]-lifetime))*.25
            x[:,32]=rec(np.minimum(lastany[dest],lastany[s]))
        if lastfresh[s]>=0:
            y=mat[s];cand=np.flatnonzero(y==lastfresh[s])
            cut=lastfresh[s];h=hops[cand].sum(0)
            # Counts after last novel interaction, excluding the simultaneous basket
            fromidx=np.searchsorted(t,t[cut],side='right');l=max(st[max(0,r-10000)],fromidx)
            rr=vc[l:r];cc=np.bincount(rr,minlength=M)
            x[:,22:30]=np.column_stack([np.log1p(cc),np.log1p(100*cc/(wk+1)),10/np.log2(2+np.abs(last-cut)),
                 (last>cut).astype(float),np.log1p(h),np.log1p(100*h/(new+1)),rec(latest[cand].max(0)),np.log1p(20*h/(hops[cand].sum()+1))])
    b.flush();print(n,'profiles',round(time.time()-tic,2),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:list(pool.map(profiles,sys.argv[1:] or NAMES))
