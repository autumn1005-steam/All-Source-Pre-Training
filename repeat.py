from neural import *
def trainall():
    bank={n:sampling(n)[0] for n in NAMES}
    for n in NAMES:
        src=[s for s in NAMES if s!=n]
        store=torch.load('new/core_'+n+'.pt',map_location='cpu',weights_only=True)
        for i in range(5):
            p=Path('new/net_'+n+'_'+str(i)+'.pt')
            if p.exists():continue
            if i==0:models={k:store[k] for k in ['all','sham','flat']}
            else:models={k:train(bank,src,'all' if k=='sham' else k,seed=731+i,sham=k=='sham').cpu().state_dict() for k in ['all','sham','flat']}
            torch.save(models,p)
        print('trained',n,flush=True)
if __name__=='__main__':trainall()
