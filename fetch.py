import urllib.request as U,concurrent.futures as C
from pathlib import Path
import hashlib,json
def fetch(n):
    p=Path('data')/('ml_'+n+'.csv')
    if p.exists():return
    for host in ['huggingface.co']:
        try:
            url=f'https://{host}/datasets/WeiChow/DyGraphs/resolve/main/{n}/ml_{n}.csv'
            data=U.urlopen(url,timeout=240).read()
            assert b',' in data[:80] and len(data)>500000
            print(n,url,len(data),data[:90],data.count(b'\n'),flush=True)
            fp=Path('rolling')/(n+'.json')
            if fp.exists():assert hashlib.sha256(data).hexdigest()==json.loads(fp.read_text())['hash']
            p.write_bytes(data)
            return
        except Exception as e:print(n,host,e,flush=True)
if __name__=='__main__':
    Path('data').mkdir(exist_ok=True)
    with C.ThreadPoolExecutor(5) as pool:list(pool.map(fetch,['wikipedia','reddit','mooc','enron','uci','lastfm','Contacts']))
