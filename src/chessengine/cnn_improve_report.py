"""One-shot fresh final test after validation winner freeze; paired game bootstrap."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np
import torch

from .cnn_improve import build_policy
from .cnn_improve_data import preflight
from .cnn_improve_train import Inputs, evaluate, selection_key
from .common import digest, read_json
from .elite_data import atomic_json
from .reference_train import torch_from_export
from .train import trusted_load


def choose_winner(root, output):
    output=Path(output)
    results={k:read_json(output/k/'complete.json') for k in ('control','candidate')}
    if any(r['best'] is None or r['status'] not in ('complete','early-stopped') for r in results.values()):
        raise ValueError('Incomplete campaign; no confirmatory winner')
    if any(r['dataset_sha256']!=digest(Path(root)/'dataset.json') for r in results.values()):
        raise ValueError('Training results refer to another dataset')
    # Epoch only breaks ties within a run. Between recipes, exact metric ties favor control.
    keys={k:selection_key(r['best']['validation'],0) for k,r in results.items()}
    winner='candidate' if keys['candidate'] > keys['control'] else 'control'
    receipt=dict(winner=winner,selection='validation-only',results=results,
                 dataset_sha256=digest(Path(root)/'dataset.json'),
                 selected_checkpoint_sha256=digest(output/winner/'selected.npz'))
    frozen=output/'winner.json'
    if frozen.exists() and read_json(frozen)!=receipt:
        raise ValueError('Winner already frozen with another identity')
    atomic_json(frozen,receipt)
    return receipt


def bootstrap_difference(rows, ids, samples=2000, seed=42):
    games={g:i for i,g in enumerate(sorted(set(ids)))}
    sums=np.zeros((len(games),2))
    for value,g in zip(rows,ids):
        sums[games[g]] += [value,1]
    rng=np.random.default_rng(seed)
    values=[]
    for _ in range(samples):
        draw=sums[rng.integers(0,len(sums),len(sums))].sum(0)
        values.append(draw[0]/draw[1])
    return [float(v) for v in np.quantile(values,[.025,.975])]


def subgroup(rows, metadata):
    groups=defaultdict(list)
    for i,r in enumerate(metadata):
        for key in ('month','phase','time_control'):
            groups[key+':'+str(r.get(key) or 'unknown')].append(i)
        rating=r.get('white_elo') if r['fen'].split()[1]=='w' else r.get('black_elo')
        try:
            rating=int(rating)
            label='<2300' if rating<2300 else '2300-2499' if rating<2500 else '2500+'
        except (ValueError,TypeError):
            label='unknown'
        groups['side_to_move_rating:'+label].append(i)
    return {g:dict(positions=len(ix),top1=float(rows[ix,3].mean()),top3=float(rows[ix,4].mean()),
                    top5=float(rows[ix,5].mean()),target_coverage=float(rows[ix,2].mean())) for g,ix in groups.items()}


def final_test(root, output, reference, device='cpu', deadline=float('inf')):
    root,output=Path(root),Path(output)
    preflight(root)
    frozen=read_json(output/'winner.json')
    if frozen['dataset_sha256']!=digest(root/'dataset.json'):
        raise ValueError('Frozen test dataset changed')
    if (output/'final-started.json').exists():
        raise ValueError('Final test already attempted; preserve partial/failed results')
    kind=frozen['winner']
    if frozen['selected_checkpoint_sha256']!=digest(output/kind/'selected.npz'):
        raise ValueError('Selected checkpoint changed')
    if frozen['results'][kind]['torch_checkpoint_sha256']!=digest(output/kind/'best.pt'):
        raise ValueError('Selected Torch checkpoint changed')
    atomic_json(output/'final-started.json',dict(winner_sha256=frozen['selected_checkpoint_sha256'],reference_sha256=digest(reference),unix=time.time()))
    if kind=='candidate':
        data=Inputs(root,'test','candidate')
        model=build_policy(len(data.moves)).to(device)
        best=trusted_load(output/kind/'best.pt')
        if best['epoch'] != frozen['results'][kind]['best']['epoch']:
            raise ValueError('Best Torch checkpoint identity mismatch')
        model.load_state_dict(best['model'])
    else:
        model,policy=torch_from_export(output/kind/'selected.npz',device)
        data=Inputs(root,'test','control',policy.moves)
    metrics,rows=evaluate(model,data,device,return_rows=True,deadline=deadline)
    del model,data
    model,policy=torch_from_export(reference,device)
    reference_data=Inputs(root,'test','control',policy.moves)
    reference_metrics,reference_rows=evaluate(model,reference_data,device,return_rows=True,deadline=deadline)
    metadata=[json.loads(line) for line in (root/'test-records.jsonl').open()]
    gids=[r['game_id'] for r in metadata]
    interval=bootstrap_difference(rows[:,3]-reference_rows[:,3],gids)
    result=dict(winner=kind,dataset_sha256=frozen['dataset_sha256'],winner_checkpoint_sha256=frozen['selected_checkpoint_sha256'],
        reference_checkpoint_sha256=digest(reference),metrics=metrics,reference_metrics=reference_metrics,
        top1_difference=metrics['top1']-reference_metrics['top1'],paired_game_bootstrap_95=interval,
        improved=interval[0]>0,source_games=len(set(gids)),bootstrap_samples=2000,
        subgroups=dict(winner=subgroup(rows,metadata),reference=subgroup(reference_rows,metadata)),
        interpretation='One-seed human-move agreement; no playing-strength or causal attribution claim.')
    np.savez_compressed(output/'final-rows.npz',winner=rows,reference=reference_rows)
    atomic_json(output/'final.json',result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['freeze','final'])
    p.add_argument('--root',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--reference')
    p.add_argument('--device',default='cpu')
    p.add_argument('--deadline',type=float,default=float('inf'))
    a=p.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(choose_winner(a.root,a.output) if a.command=='freeze' else final_test(a.root,a.output,a.reference,a.device,a.deadline)))


if __name__=='__main__':
    main()
