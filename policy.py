from paths import *
def locked(q,R,slot,limit=5):
    # Columns 0,1 donor-free. Last expert enters only if strictly ahead of both.
    t=q.ts.to_numpy();test=(q.split=='test').to_numpy();cat=np.digitize(q.sender_out,[1,5])
    hits=(R<=10).astype(int);ix=np.arange(len(q));choice=np.zeros(len(ix),int);baseline=choice.copy()
    worst=0;rejected=0
    for c in np.unique(cat):
        j=ix[cat==c];tt=t[j]
        starts=np.r_[0,np.flatnonzero(np.diff(tt))+1];block=np.searchsorted(starts,np.arange(len(j)),side='right')-1
        h=np.vstack([np.zeros((1,3)),hits[j].cumsum(0)])[starts]
        ref=(h[:,1]>h[:,0]).astype(int)[block];baseline[j]=ref;choice[j]=ref
        use=(h[:,2]>h[:,:2].max(1))[block]&test[j]
        gain=(hits[j,2]-hits[j,ref])*use
        # Reserve one credit per arriving request. Only recompute after timestamps with nonzero gains/losses.
        cuts=np.r_[starts,len(j)]
        credit=limit
        for r in np.unique(block[gain!=0]):
            a,b=cuts[r:r+2]
            assert (np.diff(slot[j[a:b]])>0).all()
            sel=slot[j[a:b]]<=credit
            gain[a:b]*=sel
            credit+=gain[a:b].sum()
            worst=min(worst,credit-limit)
            assert credit>=0
        net=np.add.reduceat(gain,starts)
        money=limit+np.r_[0,net.cumsum()[:-1]][block]
        active=use&(slot[j]<=money)
        rejected+=np.sum(use&~active)
        choice[j[active]]=2
        actual=hits[j,choice[j]]-hits[j,ref]
        assert np.array_equal(np.add.reduceat(actual,starts),net)
    return R[ix,choice],R[ix,baseline],choice,worst,rejected
