"""Prepared sequential campaign; no retries or protocol changes after launch."""
import argparse
from pathlib import Path
import subprocess
import sys
import time

from chessengine.common import digest, read_json
from chessengine.elite_data import atomic_json


def forecast(config, benchmarks, hourly_usd, created_unix, now=None):
    now=time.time() if now is None else now
    budget=config['budget']
    rate=hourly_usd*budget['inclusive_cad_per_usd_bound']/3600
    setup_cost=(now-created_unix)*rate
    stages={}
    for kind in ('control','candidate'):
        seconds=benchmarks[kind]['forecast_epoch_seconds']*config['training'][kind+'_epochs']+90
        stages[kind]=dict(seconds=seconds,forecast_cad=seconds*rate,allocation_cad=budget[kind+'_cad'])
    fits=setup_cost<=budget['setup_cad'] and all(s['forecast_cad']<=s['allocation_cad'] for s in stages.values())
    return dict(passed=fits,setup_cad=setup_cost,stages=stages,hourly_usd=hourly_usd,
                inclusive_hourly_cad=rate*3600,created_unix=created_unix,
                training_forecast_seconds=sum(s['seconds'] for s in stages.values()),
                absolute_operating_deadline=created_unix+(budget['operating_cad']-.25)/rate)


def seal_training_artifacts(output):
    """Verify durable volume files before acknowledging automatic compute shutdown."""
    output=Path(output)
    files={}
    for kind in ('control','candidate'):
        result=read_json(output/kind/'complete.json')
        if result['status'] not in ('complete','early-stopped'):
            raise ValueError('Cannot seal incomplete training')
        for name,field in [('selected.npz','checkpoint_sha256'),('best.pt','torch_checkpoint_sha256')]:
            if digest(output/kind/name)!=result[field]:
                raise ValueError('Completed checkpoint checksum mismatch: '+kind+'/'+name)
        names=['selected.npz','best.pt','resume.pt','metrics.json','complete.json']
        names += [f'epoch-{epoch:03}.pt' for epoch in range(1,result['completed_epochs']+1)]
        for name in names:
            files[kind+'/'+name]=digest(output/kind/name)
    files['training-complete.json']=digest(output/'training-complete.json')
    subprocess.run(['sync'],check=True,timeout=20)
    receipt=dict(passed=True,files=files,unix=time.time(),
                 purpose='Checkpoints verified on persistent volume; safe to stop compute, retain volume for local backup.')
    atomic_json(output/'training-artifacts-verified.json',receipt)
    subprocess.run(['sync'],check=True,timeout=20)
    return receipt


def run(config_path,root,output,forecast_path):
    root,output=Path(root),Path(output)
    plan=read_json(forecast_path)
    if not plan['passed'] or plan['dataset_sha256']!=digest(root/'dataset.json') or plan['config_sha256']!=digest(config_path):
        raise ValueError('Campaign forecast/data/config gate failed')
    if (output/'campaign-started.json').exists():
        raise ValueError('Campaign already attempted; no automatic retry')
    if time.time()>plan['launch_before_unix']:
        raise ValueError('Forecast launch window expired')
    output.mkdir(parents=True,exist_ok=True)
    atomic_json(output/'campaign-started.json',dict(unix=time.time(),forecast_sha256=digest(forecast_path)))
    try:
        for kind in ('control','candidate'):
            stage=plan['stages'][kind]
            deadline=min(time.time()+stage['allocation_cad']/plan['inclusive_hourly_cad']*3600,
                         plan['absolute_operating_deadline']-120)
            # Reject before training if startup delays have exhausted the allocation.
            if time.time()+stage['seconds']>deadline:
                raise TimeoutError('Insufficient budget to start '+kind)
            cmd=[sys.executable,'-u','-m','chessengine.cnn_improve_train','train','--config',str(config_path),
                 '--root',str(root),'--kind',kind,'--output',str(output/kind),'--device','cuda','--deadline',str(deadline)]
            with (output/(kind+'.log')).open('w') as log:
                process=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
                try:
                    rc=process.wait(timeout=max(1,deadline-time.time()))
                except subprocess.TimeoutExpired:
                    process.terminate()
                    try:
                        process.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                    raise TimeoutError(kind+' exceeded stage deadline') from None
            result=read_json(output/kind/'complete.json') if rc==0 else None
            if rc or not result or result['status']=='budget-paused' or not result['checkpoint_sha256']:
                raise RuntimeError(kind+' did not complete within its frozen allocation')
        atomic_json(output/'training-complete.json',dict(unix=time.time(),status='complete'))
        seal_training_artifacts(output)
    except Exception as exc:
        atomic_json(output/'job-failed.json',dict(type=type(exc).__name__,message=str(exc),unix=time.time()))
        raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/cnn-improvement.json')
    p.add_argument('--root',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--forecast',required=True)
    a=p.parse_args()
    run(a.config,a.root,a.output,a.forecast)
