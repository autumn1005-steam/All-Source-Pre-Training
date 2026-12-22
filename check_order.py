from walk import *
def test():
    n='Contacts'
    q,d,ix,u,v,t,dest,vc=source(n)
    z=np.load('routes/Contacts_order.npz')['conflict'];m=np.load(ROOT/'cache/Contacts.npz')['ok']
    assert not z[np.arange(len(ix)),vc[ix]].any()
    size=max(u.max(),v.max())+1
    first=~d.duplicated(['u','i']).to_numpy()
    rows=np.flatnonzero(first)
    sampled=np.random.default_rng(453).choice(len(ix),200,replace=False)
    for i in sampled:
        past=rows[t[rows]<t[ix[i]]]
        A=sp.csr_matrix((np.ones(len(past)),(v[past],u[past])),shape=(size,size))
        a=sp.csgraph.breadth_first_order(A,u[ix[i]],directed=True,return_predecessors=False)
        assert np.array_equal(z[i],np.isin(dest,a)&m[i])
    print('Validated 200 historical reverse searches and all Contacts destination ranks.')
if __name__=='__main__':test()
