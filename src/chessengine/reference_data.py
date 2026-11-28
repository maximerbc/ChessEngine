"""Frozen game-level data preparation; duplicate training observations are retained."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sqlite3
import time

import numpy as np

from .common import digest, json_hash, read_json
from .elite_data import atomic_json, source_games, rows_from_file
from .reference_cnn import encode_board, schema


def identity(game):
    return json_hash(dict(initial=game.board().fen(), moves=[m.uci() for m in game.mainline_moves()]))


def split_game(gid):
    return 'audit' if int(gid, 16) % 10 == 0 else 'train'


def game_positions(game):
    if game.errors or game.headers.get('Variant', 'Standard') != 'Standard':
        return
    board = game.board()
    if not board.is_valid() or board.chess960:
        return
    repeats = Counter()
    repeated = False
    for ply, move in enumerate(game.mainline_moves()):
        key = ' '.join(board.fen().split()[:4])
        repeats[key] += 1
        repeated |= repeats[key] >= 2
        if (board.is_game_over(claim_draw=False)
                or ((repeated or board.halfmove_clock >= 99)
                    and board.is_game_over(claim_draw=True))):
            return
        if move not in board.legal_moves:
            raise ValueError('Illegal PGN move')
        yield ply, key, board.copy(stack=False), move.uci()
        board.push(move)


def prepare(config, root, archive, old_root):
    if os.environ.get('PYTHONHASHSEED') != config['hash_seed']:
        raise ValueError('Launch preparation with PYTHONHASHSEED=42')
    root, old_root, archive = Path(root), Path(old_root), Path(archive)
    root.mkdir(parents=True, exist_ok=True)
    if (root / 'dataset.json').exists():
        return preflight(root, config)
    if any(root.glob('*.npy')):
        raise ValueError('Incomplete preparation exists; preserve it and use a fresh output directory')
    if digest(archive) != config['archive_sha256']:
        raise ValueError('Elite archive checksum mismatch')
    old = read_json(old_root / 'dataset.json')
    exclusion = old_root / 'exclusions.sqlite'
    if digest(exclusion) != read_json(old_root / 'exclusions.json')['sha256']:
        raise ValueError('Old exclusion database checksum mismatch')
    db = sqlite3.connect(root / 'positions.sqlite')
    db.execute('PRAGMA journal_mode=WAL')
    db.execute('ATTACH DATABASE ? AS excluded', (str(exclusion),))
    db.execute('CREATE TABLE heldout (id TEXT PRIMARY KEY) WITHOUT ROWID')
    for part in old['shards']:
        if part['split'] not in ['validation', 'test']:
            continue
        if digest(old_root / part['records']) != part['records_sha256']:
            raise ValueError('Previous held-out records changed')
        db.executemany('INSERT OR IGNORE INTO heldout VALUES (?)',
                       ((r['game_id'],) for r in rows_from_file(old_root / part['records'])))
    db.execute('CREATE TABLE positions (key TEXT PRIMARY KEY) WITHOUT ROWID')
    db.execute('CREATE TABLE audit_positions (key TEXT PRIMARY KEY) WITHOUT ROWID')
    db.execute('CREATE TABLE accepted_games (id TEXT PRIMARY KEY, split TEXT) WITHOUT ROWID')
    db.commit()
    began = time.perf_counter()
    counts, file_hashes, vocabulary = {}, {}, set()
    for split, n in config['positions'].items():
        x = np.lib.format.open_memmap(root / f'{split}-x.npy', mode='w+', dtype=np.uint8, shape=(n, 104))
        targets = np.lib.format.open_memmap(root / f'{split}-moves.npy', mode='w+', dtype='U5', shape=(n,))
        gids = np.lib.format.open_memmap(root / f'{split}-games.npy', mode='w+', dtype='S64', shape=(n,))
        count = 0
        games_seen = set()
        with (root / f'{split}-games.jsonl').open('w') as histories, (root / f'{split}-legal.jsonl').open('w') as legal_out:
            for game in source_games(archive):
                gid = identity(game)
                if split_game(gid) != split or gid in games_seen:
                    continue
                games_seen.add(gid)
                if db.execute('SELECT 1 FROM excluded.games WHERE key=?', (gid,)).fetchone():
                    continue
                if split == 'train' and db.execute('SELECT 1 FROM heldout WHERE id=?', (gid,)).fetchone():
                    continue
                pairs = list(game_positions(game))
                if not pairs:
                    continue
                # A whole game touching a reserved evaluation position is excluded.
                if any(db.execute('SELECT 1 FROM excluded.reserved WHERE key=?', (p[1],)).fetchone() for p in pairs):
                    continue
                start = count
                for ply, key, board, move in pairs:
                    if split == 'audit':
                        if db.execute('SELECT 1 FROM positions WHERE key=?', (key,)).fetchone():
                            continue
                        if db.execute('SELECT 1 FROM audit_positions WHERE key=?', (key,)).fetchone():
                            continue
                        db.execute('INSERT INTO audit_positions VALUES (?)', (key,))
                    else:
                        db.execute('INSERT OR IGNORE INTO positions VALUES (?)', (key,))
                        vocabulary.add(move)
                    x[count] = np.packbits(encode_board(board).ravel().astype(np.uint8))
                    targets[count], gids[count] = move, gid
                    if split == 'audit':
                        legal_out.write(json.dumps(dict(index=count, game_id=gid, ply=ply,
                            fen=board.fen(), legal=[m.uci() for m in board.legal_moves]), separators=(',', ':')) + '\n')
                    count += 1
                    if count == n:
                        break
                if count > start:
                    db.execute('INSERT INTO accepted_games VALUES (?, ?)', (gid, split))
                    histories.write(json.dumps(dict(game_id=gid, initial_fen=game.board().fen(),
                        moves=[m.uci() for m in game.mainline_moves()], start=start, end=count),
                        separators=(',', ':')) + '\n')
                if count // 100000 != start // 100000 or count == n:
                    db.commit()
                    print(json.dumps(dict(split=split, count=count, seconds=time.perf_counter()-began)), flush=True)
                if count == n:
                    break
        if count != n:
            raise ValueError(f'Frozen November archive exhausted: {split} {count}/{n}; no silent source expansion')
        x.flush()
        targets.flush()
        gids.flush()
        del x, targets, gids
        counts[split] = count
        db.commit()
    moves = list(vocabulary)  # Same enumerate(set(moves)) ordering, with pinned PYTHONHASHSEED.
    atomic_json(root / 'vocabulary.json', dict(moves=moves, sha256=json_hash(moves), hash_seed='42'))
    lookup = {move: i for i, move in enumerate(moves)}
    for split, n in counts.items():
        raw = np.load(root / f'{split}-moves.npy', mmap_mode='r')
        y = np.lib.format.open_memmap(root / f'{split}-y.npy', mode='w+', dtype=np.int64, shape=(n,))
        for start in range(0, n, 100000):
            y[start:start+100000] = [lookup.get(str(m), -1) for m in raw[start:start+100000]]
        y.flush()
        del y
    db.close()
    for p in sorted(root.iterdir()):
        if p.suffix in ['.npy', '.jsonl'] or p.name == 'vocabulary.json':
            file_hashes[p.name] = digest(p)
    result = dict(config=config, counts=counts, files=file_hashes, architecture=schema(moves),
                  archive_sha256=digest(archive), old_dataset_sha256=digest(old_root / 'dataset.json'),
                  exclusions_sha256=digest(exclusion), seconds=time.perf_counter()-began,
                  train_duplicates='retained', audit_position_overlap=0,
                  prior_heldout_games_excluded=True)
    atomic_json(root / 'dataset.json', result)
    return result


def preflight(root, config=None):
    root = Path(root)
    data = read_json(root / 'dataset.json')
    if config is not None and data['config'] != config:
        raise ValueError('Frozen data/config mismatch')
    for name, checksum in data['files'].items():
        if Path(name).name != name or digest(root / name) != checksum:
            raise ValueError('Dataset member checksum mismatch: ' + name)
    vocabulary = read_json(root / 'vocabulary.json')
    if json_hash(vocabulary['moves']) != vocabulary['sha256']:
        raise ValueError('Dataset vocabulary mismatch')
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/reference-cnn.json')
    parser.add_argument('--root', required=True)
    parser.add_argument('--archive', required=True)
    parser.add_argument('--old-root', required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(read_json(args.config), args.root, args.archive, args.old_root), indent=2))


if __name__ == '__main__':
    main()
