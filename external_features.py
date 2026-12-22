from features import *
import shutil,urllib.request as U
EX=['CanParl','USLegis','bitcoin']
def run():
    for f in ['data','temp','cache','rolling','ranks']:Path('extra/'+f).mkdir(exist_ok=True,parents=True)
    os.chdir('extra')
    from paths import extend
    from walk import diffusion
    from timed import profiles
    from basket import contexts
    for n in EX:
        p=Path('data/ml_'+n+'.csv')
        if not p.exists():
            U.urlretrieve('https://huggingface.co/datasets/WeiChow/DyGraphs/resolve/main/'+n+'/'+p.name,p)
        h=Path('rolling/'+n+'.json')
        if not h.exists():h.write_text(json.dumps(dict(hash=hashlib.sha256(p.read_bytes()).hexdigest())))
        if not Path('cache/'+n+'.csv').exists():prepare(n)
        extend(n);diffusion(n);profiles(n);contexts(n)
        shutil.copy('cache/'+n+'.csv',n+'.csv')
if __name__=='__main__':run()
