"""Bounded on-Pod verification/benchmarks, followed by a frozen launch forecast."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from chessengine.common import digest,read_json
from chessengine.elite_data import atomic_json
from run_cnn_improvement import forecast
from verify_cnn_improvement import verify_package


def prepare(root,output,created_unix,hourly_usd):
    root,output=Path(root),Path(output)
    output.mkdir(parents=True,exist_ok=True)
    cfg=read_json('configs/cnn-improvement.json')
    setup_deadline=created_unix+cfg['budget']['setup_cad']/(
        hourly_usd*cfg['budget']['inclusive_cad_per_usd_bound'])*3600
    atomic_json(output/'preflight.json',verify_package())
    benchmarks={}
    for kind in ('control','candidate'):
        log=output/(kind+'-benchmark.log')
        with log.open('w') as stream:
            cmd=[sys.executable,'-u','-m','chessengine.cnn_improve_train','benchmark',
                 '--root',str(root),'--kind',kind,'--device','cuda']
            subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT,check=True,
                           timeout=max(1,setup_deadline-time.time()-30))
        benchmarks[kind]=json.loads(log.read_text().splitlines()[-1])
    plan=forecast(cfg,benchmarks,hourly_usd,created_unix)
    plan.update(benchmarks=benchmarks,dataset_sha256=digest(root/'dataset.json'),
                config_sha256=digest('configs/cnn-improvement.json'),launch_before_unix=time.time()+120)
    atomic_json(output/'forecast.json',plan)
    return plan


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',default='data')
    p.add_argument('--output',default='outputs')
    p.add_argument('--created-unix',type=float,required=True)
    p.add_argument('--hourly-usd',type=float,required=True)
    a=p.parse_args()
    print(json.dumps(prepare(a.root,a.output,a.created_unix,a.hourly_usd)))
