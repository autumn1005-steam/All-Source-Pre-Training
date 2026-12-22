"""Run from a fresh checkout. Each stage writes its own intermediate files."""
import argparse, subprocess, sys
from pathlib import Path
root=Path(__file__).resolve().parent
stages={
'prepare':['fetch','features','paths','walk','timed','basket'],
'reference':['rules','neural core','repeat','adapt','build_reference','validate'],
'train':['model pilot','model','score','model large','shuffled_models','more','stack','selective','small','dose'],
'report':['guard','audit','effects','evaluation/blocks','evaluation/stability','figures_src/derive','figures_src/plots','figures_src/profiles'],
'extended':['external_features','external','external_summary','route intact','donors','experts intact','order','check_order','memory','fusion','baselines','lambda_rank','project','routing_audit','compare_all','architecture3d','route_figure']}
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['all',*stages])
    p.add_argument('--dry-run',action='store_true')
    args=p.parse_args()
    if not args.dry_run:
        for k in ['cache','temp','baseline','old','new','trained','ranks','routes','figures']:
            (root/k).mkdir(exist_ok=True)
    for stage,commands in stages.items():
        if args.stage not in ('all',stage):continue
        for cmd in commands:
            k,*tail=cmd.split()
            assert (root/(k+'.py')).is_file()
            print('Running',cmd,flush=True)
            if not args.dry_run:
                subprocess.run([sys.executable,k+'.py',*tail],cwd=root,check=True)
