"""Construct the 54-feature Paths comparison and request slots from earlier stages."""
from pathlib import Path
import shutil
import pandas as pd
import numpy as np
from features import NAMES, SEEDS
from audit import meta

def build(n):
    raw = pd.read_csv('data/ml_'+n+'.csv',usecols=['u','ts'])
    depth = raw.groupby('u').cumcount()-raw.groupby(['u','ts']).cumcount()
    slots = raw.groupby([raw.ts,np.digitize(depth,[1,5])],sort=False).cumcount()+1
    cache = pd.read_csv('cache/'+n+'.csv')
    rows = cache.loc[cache.split!='fit','row'].to_numpy()
    np.save('old/slots_'+n+'.npy',slots.to_numpy()[rows])
    q = meta(n)
    assert np.array_equal(q.row, rows)
    with np.load('new/scale_'+n+'.npz') as x:
        ranks = dict(zip(x['names'],x['rank'].T))
    result = {k+'_'+str(s): ranks[k+'_'+str(s)] for k in ('Plain','Ridge','SoftNull') for s in SEEDS}
    result['Starter'] = np.load('old/rules_'+n+'.npz')['Starter']
    assert all(len(v)==len(rows) for v in result.values())
    np.savez_compressed('baseline/'+n+'.npz',**result)

if __name__ == '__main__':
    for n in NAMES:
        build(n)
    for j in range(5):
        name='net_Contacts_'+str(j)+'.pt'
        shutil.copyfile(Path('new')/name,Path('trained')/name)
