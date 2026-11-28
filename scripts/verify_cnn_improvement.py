"""Artifact verification and CPU NumPy export parity; no training or final selection."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from chessengine.cnn_improve import NumpyPolicy,build_policy
from chessengine.cnn_improve_train import Inputs
from chessengine.common import digest,read_json
from chessengine.elite_data import atomic_json
from chessengine.reference_train import runtime,torch_from_export
from chessengine.train import trusted_load


def verify_package():
    stamp=read_json('source-revision.json')
    for name,sha in stamp['files'].items():
        if '..' in Path(name).parts or Path(name).is_absolute() or digest(name)!=sha:
            raise ValueError('Package checksum mismatch: '+name)
    config=read_json('configs/cnn-improvement.json')
    if any(runtime()[k]!=v for k,v in config['runtime'].items()):
        raise ValueError('Pinned runtime mismatch')
    if not torch.cuda.is_available():
        raise ValueError('CUDA unavailable')
    return dict(passed=True,source_commit=stamp['commit'],files=len(stamp['files']),runtime=runtime())


def parity(root,output,kind,samples=64):
    root,output=Path(root),Path(output)
    data=Inputs(root,'validation',kind)
    if kind=='candidate':
        policy=NumpyPolicy(output/kind/'selected.npz')
        model=build_policy(len(data.moves))
        model.load_state_dict(trusted_load(output/kind/'best.pt')['model'])
    else:
        model,policy=torch_from_export(output/kind/'selected.npz','cpu')
    model.eval()
    checks=[]
    timings=[]
    torch.set_num_threads(1)
    with torch.inference_mode():
        for i in np.linspace(0,len(data.y)-1,min(samples,len(data.y)),dtype=int):
            x,y,mask=data.batch([i],'cpu')
            expected=model(x)[0].numpy()
            began=time.perf_counter()
            actual=policy.logits(x[0].numpy())
            timings.append((time.perf_counter()-began)*1000)
            legal=mask[0].numpy()
            ea=np.flatnonzero(legal)[np.argsort(-expected[legal],kind='stable')]
            aa=np.flatnonzero(legal)[np.argsort(-actual[legal],kind='stable')]
            checks.append(dict(index=int(i),max_logit_error=float(np.max(np.abs(expected-actual))),
                passed=bool(np.allclose(expected,actual,atol=2e-4,rtol=2e-5) and ea[:1].tolist()==aa[:1].tolist())))
    result=dict(passed=all(c['passed'] for c in checks),recipe=kind,samples=len(checks),checks=checks,
                numpy_inference_median_ms=float(np.median(timings)),numpy_inference_p95_ms=float(np.quantile(timings,.95)),
                checkpoint_sha256=digest(output/kind/'selected.npz'))
    atomic_json(output/(kind+'-parity.json'),result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['package','parity'])
    p.add_argument('--root',default='data')
    p.add_argument('--output',default='outputs')
    p.add_argument('--kind',choices=['candidate','control'],default='candidate')
    a=p.parse_args()
    print(json.dumps(verify_package() if a.command=='package' else parity(a.root,a.output,a.kind)))
