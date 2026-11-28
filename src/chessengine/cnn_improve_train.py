"""Validation-selected, resumable two-recipe training with hard stage deadlines."""
import argparse
import json
from pathlib import Path
import time

import chess
import numpy as np
import torch
import torch.nn.functional as F

from .cnn_improve import STUDY, build_policy, export_policy, relative_move
from .cnn_improve_data import preflight
from .common import digest, json_hash, read_json
from .elite_data import atomic_json
from .elite_policy import MOVES
from .reference_cnn import build_policy as build_reference, export_policy as export_reference
from .reference_train import runtime, source_commit
from .train import seed_all, rng_state, restore_rng, save_state, trusted_load


def source_hashes():
    return {name: digest(Path(__file__).with_name(name+'.py')) for name in
            ('cnn_improve', 'cnn_improve_data', 'cnn_improve_train', 'reference_cnn', 'train')}


class Inputs:
    def __init__(self, root, split, kind, moves=None):
        root = Path(root)
        self.kind = kind
        self.moves = moves or read_json(root/f'{kind}-vocabulary.json')['moves']
        lookup = {m:i for i,m in enumerate(self.moves)}
        self.mapping = np.array([[lookup.get(relative_move(chess.Move.from_uci(m), bool(turn)).uci()
                                if kind == 'candidate' else m, -1) for m in MOVES] for turn in (0, 1)], dtype=np.int64)
        self.x = np.load(root/f'{split}-{ "relative" if kind == "candidate" else "absolute"}.npy')
        self.state = np.load(root/f'{split}-state.npy')
        self.raw_y = np.load(root/f'{split}-target.npy')
        self.y = self.mapping[self.state[:,2], self.raw_y]
        self.offsets = np.load(root/f'{split}-offsets.npy')
        self.legal = np.fromfile(root/f'{split}-legal.bin', dtype='<u2')
        if (len(self.offsets) != len(self.y)+1 or self.offsets[0] != 0
                or self.offsets[-1] != len(self.legal) or np.any(np.diff(self.offsets) <= 0)):
            raise ValueError('Corrupt legal move offsets')

    def batch(self, ids, device):
        ids = np.asarray(ids, dtype=np.int64)
        planes = 19 if self.kind == 'candidate' else 13
        x = np.unpackbits(self.x[ids], axis=1).reshape(-1, planes, 8, 8).astype(np.float32)
        if self.kind == 'candidate':
            extra = np.broadcast_to((self.state[ids, :2] / np.array([100., 2.]))[:, :, None, None], (len(ids), 2, 8, 8))
            x = np.concatenate((x, extra.astype(np.float32)), axis=1)
        starts, lengths = self.offsets[ids], self.offsets[ids+1]-self.offsets[ids]
        rows = np.repeat(np.arange(len(ids)), lengths)
        group_starts = np.repeat(np.cumsum(lengths)-lengths, lengths)
        indices = np.repeat(starts, lengths) + np.arange(len(rows)) - group_starts
        values = self.mapping[self.state[ids[rows], 2], self.legal[indices]]
        mask = np.zeros((len(ids), len(self.moves)), dtype=bool)
        represented = values >= 0
        mask[rows[represented], values[represented]] = True
        y = self.y[ids]
        if np.any((y >= 0) & ~mask[np.arange(len(ids)), np.maximum(y, 0)]):
            raise ValueError('Target missing from legal mask')
        return (torch.from_numpy(x).to(device), torch.from_numpy(y).to(device),
                torch.from_numpy(mask).to(device))


def legal_logits(logits, mask):
    if logits.shape != mask.shape or not torch.isfinite(logits).all():
        raise ValueError('Invalid logits/mask')
    return logits.masked_fill(~mask, -1e9)


def evaluate(model, data, device, ids=None, batch_size=256, return_rows=False, deadline=float('inf')):
    model.eval()
    ids = np.arange(len(data.y)) if ids is None else np.asarray(ids)
    totals = np.zeros(8, dtype=np.float64)
    rows = []
    with torch.inference_mode():
        for start in range(0, len(ids), batch_size):
            if time.time() > deadline-30:
                raise TimeoutError('Evaluation deadline reached')
            x, y, mask = data.batch(ids[start:start+batch_size], device)
            logits = model(x)
            masked = legal_logits(logits, mask)
            represented = y >= 0
            full_ce = F.cross_entropy(logits, y, ignore_index=-1, reduction='none')
            legal_ce = F.cross_entropy(masked, y, ignore_index=-1, reduction='none')
            ranks = masked.argsort(dim=1, descending=True, stable=True)
            correct = [(ranks[:, :min(k, logits.shape[1])] == y[:, None]).any(1) & represented for k in (1,3,5)]
            # Columns: CE numerators, represented count, top-k counts, unsupported, count.
            values = torch.stack((full_ce, legal_ce, represented, *correct, ~mask.any(1), torch.ones_like(y)), dim=1).double().cpu().numpy()
            totals += values.sum(0)
            if return_rows:
                rows.append(values)
    n, represented = int(totals[7]), int(totals[2])
    metrics = dict(positions=n, represented_targets=represented, target_coverage=represented/n,
                   full_cross_entropy=float(totals[0]/represented) if represented else None,
                   legal_cross_entropy=float(totals[1]/represented) if represented else None,
                   top1=float(totals[3]/n), top3=float(totals[4]/n), top5=float(totals[5]/n),
                   unsupported_position_rate=float(totals[6]/n))
    return (metrics, np.concatenate(rows)) if return_rows else metrics


def selection_key(metrics, epoch):
    ce = metrics.get('legal_cross_entropy')
    return (metrics['top1'], -ce if ce is not None else -float('inf'), -epoch)


def make_training(config, kind, classes, device):
    model = (build_policy(classes) if kind == 'candidate' else build_reference(classes)).to(device)
    cfg = config[kind]
    if kind == 'candidate':
        if (cfg['channels'], cfg['blocks'], cfg['dropout']) != (64, 4, .1):
            raise ValueError('Architecture config incompatible with versioned residual schema')
        decay, no_decay = [], []
        for _, p in model.named_parameters():
            (decay if p.ndim > 1 else no_decay).append(p)
        optimizer = torch.optim.AdamW([dict(params=decay, weight_decay=cfg['weight_decay']),
                                      dict(params=no_decay, weight_decay=0.)], lr=cfg['learning_rate'])
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=cfg['schedule_factor'],
            patience=cfg['schedule_patience']-1, threshold=0., min_lr=cfg['minimum_learning_rate'])
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg['learning_rate'])
        scheduler = None
    return model, optimizer, scheduler


def train(config, root, kind, output, device='cpu', resume=False, deadline=float('inf'), stop_steps=None):
    root, output = Path(root), Path(output)
    data_manifest = preflight(root, config)
    if any(runtime()[k] != v for k,v in config['runtime'].items()):
        raise ValueError('Pinned runtime mismatch')
    if device not in ('cpu', 'cuda') or device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('No implicit device fallback')
    output.mkdir(parents=True, exist_ok=True)
    if (output/'failure.json').exists():
        raise ValueError('Preserve failed attempt; automatic retries forbidden')
    if (output/'resume.pt').exists() and not resume:
        raise ValueError('Existing run requires explicit resume')
    seed_all(config['seed'])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(device == 'cpu')
    training, validation = Inputs(root, 'train', kind), Inputs(root, 'validation', kind)
    if np.any(training.y < 0):
        raise ValueError('Unrepresented training target')
    model, optimizer, scheduler = make_training(config, kind, len(training.moves), device)
    signature = json_hash(dict(config=config, dataset=digest(root/'dataset.json'), kind=kind,
                               sources=source_hashes(), device=device, runtime=runtime()))
    state = dict(signature=signature, epoch=0, cursor=0, steps=0, order=None, history=[], best=None,
                 stale=0, online_sum=0., online_n=0, elapsed=0.)
    if resume:
        loaded = trusted_load(output/'resume.pt')
        if loaded['signature'] != signature:
            raise ValueError('Resume signature mismatch')
        model.load_state_dict(loaded.pop('model'))
        optimizer.load_state_dict(loaded.pop('optimizer'))
        if scheduler:
            scheduler.load_state_dict(loaded['scheduler'])
        loaded.pop('scheduler')
        restore_rng(loaded.pop('rng'))
        cuda_rng = loaded.pop('cuda_rng')
        if device == 'cuda':
            torch.cuda.set_rng_state_all(cuda_rng)
        state = loaded
    began, base = time.monotonic(), state['elapsed']

    def save():
        state['elapsed'] = base+time.monotonic()-began
        save_state(output/'resume.pt', {**state, 'model':model.state_dict(), 'optimizer':optimizer.state_dict(),
            'scheduler':scheduler.state_dict() if scheduler else None, 'rng':rng_state(),
            'cuda_rng':torch.cuda.get_rng_state_all() if device == 'cuda' else []})
        atomic_json(output/'metrics.json', {k:v for k,v in state.items() if k != 'order'})

    batch = config[kind]['batch_size']
    max_epochs = config['training'][kind+'_epochs']
    audit_ids = np.random.default_rng(config['seed']).choice(len(training.y), min(config['training']['train_audit_positions'], len(training.y)), replace=False)
    status = 'complete'
    try:
        while state['epoch'] < max_epochs:
            if time.time() >= deadline-90:
                status = 'budget-paused'
                break
            epoch_start = time.monotonic()
            if state['order'] is None:
                state['order'] = torch.randperm(len(training.y))
            model.train()
            for offset in range(state['cursor'], len(training.y), batch):
                if time.time() >= deadline-90:
                    status = 'budget-paused'
                    break
                ids = state['order'][offset:offset+batch].numpy()
                x, y, mask = training.batch(ids, device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(x)
                loss = F.cross_entropy(legal_logits(logits, mask) if kind == 'candidate' else logits, y)
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite training loss')
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config['training']['gradient_clip'])
                if not torch.isfinite(norm):
                    raise ValueError('Nonfinite gradient')
                optimizer.step()
                state['online_sum'] += float(loss.item())*len(ids)
                state['online_n'] += len(ids)
                state['cursor'] = offset+len(ids)
                state['steps'] += 1
                if state['steps'] % config['training']['checkpoint_steps'] == 0:
                    save()
                if stop_steps is not None and state['steps'] >= stop_steps:
                    save()
                    return dict(status='test-paused', steps=state['steps'])
            if status == 'budget-paused':
                break
            try:
                val = evaluate(model, validation, device, deadline=deadline)
                train_audit = evaluate(model, training, device, audit_ids, deadline=deadline)
            except TimeoutError:
                status = 'budget-paused'
                break
            state['epoch'] += 1
            row = dict(epoch=state['epoch'], online_training_cross_entropy=state['online_sum']/state['online_n'],
                training_audit=train_audit, validation=val, seconds=time.monotonic()-epoch_start,
                learning_rate=optimizer.param_groups[0]['lr'])
            state['history'].append(row)
            key = selection_key(val, state['epoch'])
            if state['best'] is None or key > tuple(state['best']['key']):
                state['best'] = dict(key=key, epoch=state['epoch'], validation=val)
                state['stale'] = 0
                save_state(output/'best.pt', dict(model=model.state_dict(), epoch=state['epoch'], signature=signature))
            else:
                state['stale'] += 1
            if scheduler:
                scheduler.step(val['legal_cross_entropy'] if val['legal_cross_entropy'] is not None else float('inf'))
            save_state(output/f'epoch-{state["epoch"]:03}.pt', dict(model=model.state_dict(), epoch=state['epoch'], signature=signature))
            state.update(cursor=0, order=None, online_sum=0., online_n=0)
            save()
            print(json.dumps(dict(kind=kind, **row)), flush=True)
            if state['epoch'] >= config['training']['minimum_epochs'] and state['stale'] >= config['training']['patience']:
                status = 'early-stopped'
                break
        save()
        if state['best']:
            model.load_state_dict(trusted_load(output/'best.pt')['model'])
            metadata = dict(study=STUDY, kind='human-move-policy', recipe=kind, seed=config['seed'],
                epoch=state['best']['epoch'], training_positions=len(training.y), dataset_sha256=digest(root/'dataset.json'),
                source_commit=source_commit(), source_hashes=source_hashes(), runtime=runtime(), selection='validation-legal-top1')
            (export_policy if kind == 'candidate' else export_reference)(model, output/'selected.npz', training.moves, metadata)
        result = dict(status=status, kind=kind, completed_epochs=state['epoch'], best=state['best'],
                      elapsed=state['elapsed'], dataset_sha256=digest(root/'dataset.json'),
                      checkpoint_sha256=digest(output/'selected.npz') if state['best'] else None,
                      torch_checkpoint_sha256=digest(output/'best.pt') if state['best'] else None,
                      planned_max_epochs=max_epochs, dataset_splits=data_manifest['splits'])
        atomic_json(output/'complete.json', result)
        return result
    except Exception as exc:
        save()
        atomic_json(output/'failure.json', dict(type=type(exc).__name__, message=str(exc), epoch=state['epoch'], steps=state['steps']))
        raise


def benchmark(config, root, kind, device='cuda', steps=300):
    if device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA unavailable')
    seed_all(config['seed'])
    data = Inputs(root, 'train', kind)
    model, optimizer, _ = make_training(config, kind, len(data.moves), device)
    batch = config[kind]['batch_size']
    model.train()
    began = None
    for step in range(steps+20):
        if step == 20:
            if device == 'cuda':
                torch.cuda.synchronize()
            began = time.monotonic()
        start = (step*batch) % max(1, len(data.y)-batch)
        x,y,mask = data.batch(np.arange(start, min(start+batch, len(data.y))), device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = F.cross_entropy(legal_logits(logits, mask) if kind == 'candidate' else logits, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
        optimizer.step()
    if device == 'cuda':
        torch.cuda.synchronize()
    elapsed = time.monotonic()-began
    probe = evaluate(model, data, device, np.arange(min(2048,len(data.y))))
    return dict(kind=kind, steps=steps, batch_size=batch, seconds=elapsed, examples_per_second=steps*batch/elapsed,
                forecast_epoch_seconds=1.5*(len(data.y)+125000)/(steps*batch/elapsed)+3,
                parameters=sum(p.numel() for p in model.parameters()), finite=probe['legal_cross_entropy'] is not None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['train', 'benchmark'])
    p.add_argument('--config', default='configs/cnn-improvement.json')
    p.add_argument('--root', required=True)
    p.add_argument('--kind', required=True, choices=['control', 'candidate'])
    p.add_argument('--output')
    p.add_argument('--device', default='cuda')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--deadline', type=float, default=float('inf'))
    a = p.parse_args()
    cfg = read_json(a.config)
    result = benchmark(cfg,a.root,a.kind,a.device) if a.command == 'benchmark' else train(cfg,a.root,a.kind,a.output,a.device,a.resume,a.deadline)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
