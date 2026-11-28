"""Pinned FP32 final-epoch training with resumable reference DataLoader order."""
import argparse
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
import torch

from .common import digest, json_hash, read_json
from .elite_data import atomic_json
from .reference_cnn import STUDY, build_policy, export_policy, NumpyReferencePolicy
from .reference_data import preflight
from .train import seed_all, rng_state, restore_rng, save_state, trusted_load


def runtime():
    import chess
    return dict(python=platform.python_version(), torch=torch.__version__.split('+')[0],
                numpy=np.__version__, chess=chess.__version__)


def source_commit():
    repository = Path(__file__).resolve().parents[2]
    stamp = repository/'source-revision.json'
    if stamp.exists():
        return read_json(stamp)['commit']
    return subprocess.check_output(['git','rev-parse','HEAD'],cwd=repository,timeout=5).decode().strip()


def source_hashes():
    return {name: digest(Path(__file__).with_name(name + '.py')) for name in
            ['reference_cnn', 'reference_data', 'reference_train', 'train', 'elite_data', 'common']}


def reference_order(n):
    # DataLoader iterator base seed, then RandomSampler's private generator seed.
    torch.empty((), dtype=torch.int64).random_().item()
    sampler_seed = int(torch.empty((), dtype=torch.int64).random_().item())
    generator = torch.Generator().manual_seed(sampler_seed)
    return torch.randperm(n, generator=generator)


class Inputs:
    def __init__(self, root, split):
        self.x = np.load(Path(root) / f'{split}-x.npy')
        self.y = np.load(Path(root) / f'{split}-y.npy')

    def batch(self, indices, device):
        x = np.unpackbits(self.x[indices], axis=1).reshape(-1, 13, 8, 8).astype(np.float32)
        return torch.from_numpy(x).to(device), torch.from_numpy(self.y[indices]).to(device)


def train(config, root, output='fit', device='cpu', resume=False, stop_steps=None, enforce_runtime=True):
    root = Path(root)
    preflight(root, config)
    if enforce_runtime and any(runtime()[k] != v for k, v in config['runtime'].items()):
        raise ValueError('Pinned scientific runtime mismatch: ' + json.dumps(runtime()))
    if os.environ.get('PYTHONHASHSEED') != config['hash_seed']:
        raise ValueError('PYTHONHASHSEED must be set before process startup')
    if device not in ['cpu', 'cuda'] or (device == 'cuda' and not torch.cuda.is_available()):
        raise ValueError('Requested device unavailable; no implicit CPU fallback')
    directory = root / output
    directory.mkdir(exist_ok=True)
    if (directory / 'failure.json').exists():
        raise ValueError('Previous failed attempt must not be silently restarted')
    path = directory / 'resume.pt'
    if path.exists() and not resume:
        raise ValueError('Existing attempt; explicitly resume without changing the protocol')
    moves = read_json(root / 'vocabulary.json')['moves']
    seed_all(config['seed'])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    if device == 'cpu':
        torch.use_deterministic_algorithms(True)
    model = build_policy(len(moves)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config['training']['learning_rate'])
    signature = json_hash(dict(config=config, dataset=digest(root / 'dataset.json'),
                               source=source_hashes(), runtime=runtime(), device=device))
    state = dict(signature=signature, epoch=0, cursor=0, steps=0, history=[], elapsed=0.,
                 order=None, online_sum=0., batches=0, runtime=runtime(), source=source_hashes())
    if resume:
        loaded = trusted_load(path)
        if loaded['signature'] != signature:
            raise ValueError('Resume config/data/source/runtime/device mismatch')
        model.load_state_dict(loaded.pop('model'))
        optimizer.load_state_dict(loaded.pop('optimizer'))
        restore_rng(loaded.pop('rng'))
        cuda = loaded.pop('cuda_rng')
        if device == 'cuda':
            torch.cuda.set_rng_state_all(cuda)
        state = loaded
    training = Inputs(root, 'train')
    batch_size = config['training']['batch_size']
    began, base_elapsed = time.perf_counter(), state['elapsed']

    def save():
        state['elapsed'] = base_elapsed + time.perf_counter() - began
        save_state(path, {**state, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                         'rng': rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all() if device == 'cuda' else []})
        atomic_json(directory / 'metrics.json', {k: v for k, v in state.items() if k != 'order'})

    try:
        while state['epoch'] < config['training']['epochs']:
            if state['order'] is None:
                state['order'] = reference_order(len(training.y))
            model.train()
            epoch_start = time.perf_counter()
            for offset in range(state['cursor'], len(training.y), batch_size):
                if time.time() >= float(os.environ.get('REFERENCE_DEADLINE_UNIX', 'inf')) - 90:
                    save()
                    return dict(paused='budget-deadline', epoch=state['epoch'], steps=state['steps'])
                ids = state['order'][offset:offset+batch_size].numpy()
                x, y = training.batch(ids, device)
                optimizer.zero_grad()
                logits = model(x)
                loss = torch.nn.functional.cross_entropy(logits, y)
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite training loss')
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=config['training']['gradient_clip'])
                if not torch.isfinite(norm):
                    raise ValueError('Nonfinite gradient')
                optimizer.step()
                state['cursor'] = offset + len(ids)
                state['steps'] += 1
                state['online_sum'] += float(loss.item())
                state['batches'] += 1
                if state['steps'] % config['training']['checkpoint_steps'] == 0:
                    save()
                if stop_steps is not None and state['steps'] >= stop_steps:
                    save()
                    return dict(steps=state['steps'], examples=state['cursor'], elapsed=state['elapsed'])
            state['epoch'] += 1
            state['history'].append(dict(epoch=state['epoch'], online_batch_mean_ce=state['online_sum']/state['batches'],
                                         seconds=time.perf_counter()-epoch_start))
            state.update(cursor=0, order=None, online_sum=0., batches=0)
            save()
            print(json.dumps(state['history'][-1]), flush=True)
        metadata = dict(study=STUDY, seed=config['seed'], epoch=state['epoch'],
                        training_positions=len(training.y), dataset_sha256=digest(root / 'dataset.json'),
                        source_hashes=state['source'], source_commit=source_commit(), runtime=runtime(), selection='final-epoch')
        export_policy(model, directory / 'final.npz', moves, metadata)
        atomic_json(directory / 'complete.json', dict(**metadata,
                    checkpoint_sha256=digest(directory / 'final.npz'), elapsed=state['elapsed'], steps=state['steps']))
        return read_json(directory / 'complete.json')
    except Exception as exc:
        save()
        atomic_json(directory / 'failure.json', dict(type=type(exc).__name__, message=str(exc),
                                                    epoch=state['epoch'], steps=state['steps']))
        raise


def torch_from_export(path, device):
    policy = NumpyReferencePolicy(path)
    model = build_policy(len(policy.moves)).to(device)
    model.load_state_dict({k: torch.from_numpy(v).to(device) for k, v in policy.arrays.items()})
    model.eval()
    return model, policy


def parity(path, root, samples=64):
    model, policy = torch_from_export(path, 'cpu')
    x = np.load(Path(root) / 'train-x.npy', mmap_mode='r')
    import bisect
    import chess
    histories = [json.loads(line) for line in (Path(root)/'train-games.jsonl').read_text().splitlines()]
    ends = [g['end'] for g in histories]
    checks = []
    with torch.inference_mode():
        for index in np.linspace(0, len(x)-1, min(samples, len(x)), dtype=int):
            game = histories[bisect.bisect_right(ends, int(index))]
            position = chess.Board(game['initial_fen'])
            for move in game['moves'][:int(index)-game['start']]:
                position.push_uci(move)
            board = np.unpackbits(x[index]).reshape(13, 8, 8).astype(np.float32)
            from .reference_cnn import encode_board
            if not np.array_equal(board, encode_board(position)):
                raise ValueError('Packed input/full-history reconstruction mismatch')
            a = model(torch.from_numpy(board[None]))[0]
            probabilities = torch.softmax(a, dim=0).numpy()
            b, other = policy.logits(board), policy.probabilities(board)
            legal = {m.uci() for m in position.legal_moves}
            order_a = [int(i) for i in np.argsort(probabilities)[::-1] if policy.moves[int(i)] in legal]
            order_b = [int(i) for i in np.argsort(other)[::-1] if policy.moves[int(i)] in legal]
            checks.append(dict(index=int(index), logits_max_error=float(np.max(np.abs(a.numpy()-b))),
                probabilities_max_error=float(np.max(np.abs(probabilities-other))),
                passed=bool(np.allclose(a.numpy(), b, atol=2e-4, rtol=2e-5)
                    and np.allclose(probabilities, other, atol=2e-5, rtol=2e-4)
                    and order_a[:1] == order_b[:1])))
    return dict(passed=all(c['passed'] for c in checks), checks=checks)


def audit(root, device='cpu'):
    root = Path(root)
    preflight(root)
    path = root / 'fit' / 'final.npz'
    identity = dict(checkpoint_sha256=digest(path), dataset_sha256=digest(root/'dataset.json'))
    result_path = root / 'audit.json'
    if result_path.exists():
        result = read_json(result_path)
        if any(result[k] != v for k, v in identity.items()):
            raise ValueError('Audit receipt identity mismatch')
        return result
    if (root / 'audit.started.json').exists():
        raise ValueError('Audit already started; preserve failed/partial audit instead of silently rerunning')
    atomic_json(root / 'audit.started.json', identity)
    model, policy = torch_from_export(path, device)
    data = Inputs(root, 'audit')
    lookup = {m: i for i, m in enumerate(policy.moves)}
    summaries = {}
    parity_checks = []
    with (root/'audit-legal.jsonl').open() as stream, torch.inference_mode():
        for start in range(0, len(data.y), 64):
            ids = np.arange(start, min(start+64, len(data.y)))
            x, targets = data.batch(ids, device)
            logits = model(x)
            if not torch.isfinite(logits).all():
                raise ValueError('Nonfinite audit logits')
            probabilities = torch.softmax(logits, dim=1).cpu().numpy()
            represented = targets >= 0
            losses = torch.zeros(len(ids), device=device)
            losses[represented] = torch.nn.functional.cross_entropy(logits[represented], targets[represented], reduction='none')
            if not torch.isfinite(losses).all():
                raise ValueError('Nonfinite audit cross-entropy')
            for j, index in enumerate(ids):
                row = json.loads(next(stream))
                if row['index'] != int(index):
                    raise ValueError('Audit legal alignment failed')
                legal = set(row['legal'])
                order = [int(k) for k in np.argsort(probabilities[j])[::-1] if policy.moves[int(k)] in legal]
                target = int(targets[j])
                values = np.array([float(losses[j]), float(target>=0), float(target in order[:1]),
                                   float(target in order[:3]), float(not order),
                                   sum(m in lookup for m in legal)/len(legal), 1.], dtype=np.float64)
                summaries.setdefault(row['game_id'], np.zeros(7))[:] += values
                if len(parity_checks) < 64 and index % 997 == 0:
                    board = __import__('chess').Board(row['fen'])
                    ranked = policy.rank(board) if order else []
                    a = policy.moves[order[0]] if order else None
                    b = ranked[0]['move'] if ranked else None
                    parity_checks.append(dict(index=int(index), same_move=a==b))
    values = np.stack(list(summaries.values()))

    def metrics(total):
        return np.array([total[0]/total[1] if total[1] else np.nan, total[1]/total[6],
                         total[2]/total[6], total[3]/total[6], total[4]/total[6], total[5]/total[6]])

    names = ['represented_target_cross_entropy', 'target_vocabulary_coverage', 'top1', 'top3',
             'unsupported_position_rate', 'mean_legal_vocabulary_coverage']
    total = values.sum(0)
    rng = np.random.default_rng(20261126)
    draws = np.stack([metrics(values[rng.integers(len(values), size=len(values))].sum(0)) for _ in range(1000)])
    result = dict(**identity, positions=int(total[6]), source_games=len(values), represented_targets=int(total[1]),
                  metrics={name:float(v) if np.isfinite(v) else None for name,v in zip(names,metrics(total))},
                  intervals={name: np.quantile(draws[np.isfinite(draws[:,i]), i], [.025,.975]).tolist()
                             if np.isfinite(draws[:,i]).any() else None for i,name in enumerate(names)},
                  undefined_ce_bootstrap_resamples=int(np.isnan(draws[:,0]).sum()),
                  cpu_numpy_chosen_moves_match=all(c['same_move'] for c in parity_checks),
                  parity_checks=parity_checks, per_game={g: v.tolist() for g,v in summaries.items()},
                  complete=True, selection='final-epoch; no audit selection')
    if not all(math.isfinite(v) for v in result['metrics'].values() if v is not None):
        raise ValueError('Nonfinite audit metrics')
    atomic_json(result_path, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['train', 'benchmark', 'audit', 'parity'])
    parser.add_argument('--root', required=True)
    parser.add_argument('--config', default='configs/reference-cnn.json')
    parser.add_argument('--device', choices=['cpu','cuda'], default='cpu')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    config = read_json(args.config)
    if args.action == 'train':
        result = train(config, args.root, device=args.device, resume=args.resume)
    elif args.action == 'benchmark':
        result = train(config, args.root, output='benchmark', device=args.device, stop_steps=1000)
        atomic_json(Path(args.root)/'benchmark.json', result)
    elif args.action == 'audit':
        result = audit(args.root, args.device)
    else:
        result = parity(Path(args.root)/'fit/final.npz', args.root)
        atomic_json(Path(args.root)/'parity.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
