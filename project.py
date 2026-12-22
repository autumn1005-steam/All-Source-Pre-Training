from route import *
from sklearn.manifold import TSNE
@torch.no_grad()
def extract():
    net=readnet('Contacts','combined',0)
    rows=[];allh=[]
    for n in NAMES:
        data=data_for(n);q=data[0]
        ix=np.sort(np.random.default_rng(811).choice(np.flatnonzero(q.split=='test'),400,replace=False))
        for sub in np.array_split(ix,10):
            f,mask,y=m.give(data,sub)
            x=f[torch.arange(len(y),device=dev),y].index_select(1,net.cols).float()
            h=net.body[:-1](x)
            allh.append(h.cpu().numpy())
        rows+=list(zip([n]*len(ix),q.row.iloc[ix]))
    a=np.vstack(allh)
    z=TSNE(n_components=2,perplexity=35,learning_rate='auto',metric='euclidean',init='pca',random_state=817,max_iter=1000).fit_transform(a)
    p=pd.DataFrame(rows,columns=['domain','row']);p[['x','y']]=z;p.to_csv(out/'projection.csv',index=False)
    np.savez_compressed(out/'hidden.npz',features=a)
if __name__=='__main__':extract()
