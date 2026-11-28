"""Frozen multi-month game splits and disk-backed absolute/relative leakage audit."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sqlite3
import time

import chess
import numpy as np

from .cnn_improve import STUDY, encode_board, position_keys, relative_move
from .common import digest, read_json
from .elite_data import atomic_json, download, source_games, rows_from_file
from .elite_policy import MOVE_IDS, encode_board as absolute_encode
from .reference_data import identity

DATA_FORMAT = 'human-residual-data-v1'


def canonical_key(key):
    board, turn, castle, ep = key.split()
    if turn == 'w':
        return key
    castle = ''.join(c for c in 'KQkq' if c in castle.swapcase()) or '-'
    ep = '-' if ep == '-' else ep[0] + str(9-int(ep[1]))
    return ' '.join(('/'.join(r.swapcase() for r in board.split('/')[::-1]), 'w', castle, ep))


def split_game(gid, month):
    return 'test' if month == '2025-10' else 'validation' if int(gid, 16) % 10 == 0 else 'train'


def positions(game):
    if game.errors or game.headers.get('Variant', 'Standard') != 'Standard':
        return
    board = game.board()
    if not board.is_valid() or board.chess960:
        return
    counts = Counter()
    repeated = False
    for ply, move in enumerate(game.mainline_moves()):
        key = position_keys(board)[0]
        counts[key] += 1
        repeated |= counts[key] >= 2
        if (board.is_game_over(claim_draw=False) or
                ((repeated or board.halfmove_clock >= 99) and board.is_game_over(claim_draw=True))):
            return
        if move not in board.legal_moves:
            raise ValueError('Illegal PGN move')
        # Caller consumes this board before the generator advances. It has full history.
        yield ply, board, move
        board.push(move)


def create_index(root, old_root, exclusion_root):
    db = sqlite3.connect(root/'leakage.sqlite')
    db.execute('PRAGMA journal_mode=WAL')
    db.execute('PRAGMA cache_size=-32000')
    db.execute('ATTACH DATABASE ? AS old', (str(old_root/'positions.sqlite'),))
    db.execute('ATTACH DATABASE ? AS excluded', (str(exclusion_root/'exclusions.sqlite'),))
    db.execute('CREATE TABLE blocked_games (id TEXT PRIMARY KEY, training_only INTEGER) WITHOUT ROWID')
    db.execute('CREATE TABLE old_keys (key TEXT PRIMARY KEY) WITHOUT ROWID')
    db.execute('CREATE TABLE heldout_keys (key TEXT PRIMARY KEY) WITHOUT ROWID')
    db.execute('CREATE TABLE accepted_keys (key TEXT PRIMARY KEY, split TEXT) WITHOUT ROWID')
    db.execute('CREATE TABLE accepted_games (id TEXT PRIMARY KEY, split TEXT) WITHOUT ROWID')
    for split in ('train', 'audit'):
        for line in (old_root/f'{split}-games.jsonl').read_text().splitlines():
            db.execute('INSERT OR IGNORE INTO blocked_games VALUES (?, ?)', (json.loads(line)['game_id'], split == 'train'))
    # Prior elite heldouts remain forbidden training sources.
    old = read_json(exclusion_root/'dataset.json')
    for shard in old['shards']:
        if shard['split'] in ('validation', 'test'):
            for row in rows_from_file(exclusion_root/shard['records']):
                db.execute('INSERT OR REPLACE INTO blocked_games VALUES (?, 0)', (row['game_id'],))
                if row.get('fen'):
                    key = ' '.join(chess.Board(row['fen']).fen().split()[:4])
                    db.executemany('INSERT OR IGNORE INTO heldout_keys VALUES (?)', [(key,), (canonical_key(key),)])
    for table in ('positions', 'audit_positions'):
        for (key,) in db.execute(f'SELECT key FROM old.{table}'):
            db.executemany('INSERT OR IGNORE INTO old_keys VALUES (?)', [(key,), (canonical_key(key),)])
            if table == 'audit_positions':
                db.executemany('INSERT OR IGNORE INTO heldout_keys VALUES (?)', [(key,), (canonical_key(key),)])
    for (key,) in db.execute('SELECT key FROM excluded.reserved'):
        db.executemany('INSERT OR IGNORE INTO heldout_keys VALUES (?)', [(key,), (canonical_key(key),)])
    db.commit()
    return db


def prepare(config, root, archives, old_root, exclusion_root):
    root, old_root, exclusion_root = map(Path, (root, old_root, exclusion_root))
    root.mkdir(parents=True, exist_ok=True)
    if (root/'dataset.json').exists():
        return preflight(root, config)
    if (root/'leakage.sqlite').exists():
        raise ValueError('Preserve incomplete data attempt; choose a fresh output directory')
    began = time.monotonic()
    sources = {m: download(m, archives) for m in config['months']}
    for p in [old_root/'dataset.json', old_root/'positions.sqlite', exclusion_root/'dataset.json', exclusion_root/'exclusions.sqlite']:
        if not p.exists():
            raise ValueError('Missing historical exclusion source: '+str(p))
    if digest(exclusion_root/'exclusions.sqlite') != read_json(exclusion_root/'exclusions.json')['sha256']:
        raise ValueError('Historical exclusions changed')
    print(json.dumps(dict(stage='indexing-historical-exclusions')), flush=True)
    db = create_index(root, old_root, exclusion_root)
    manifests, vocabularies, rejected = {}, {'control': set(), 'candidate': set()}, Counter()
    # Training first ensures every later heldout excludes all training positions.
    for split in ('train', 'validation', 'test'):
        n = config['positions'][split]
        arrays = {
            'absolute': np.lib.format.open_memmap(root/f'{split}-absolute.npy', mode='w+', dtype=np.uint8, shape=(n, 104)),
            'relative': np.lib.format.open_memmap(root/f'{split}-relative.npy', mode='w+', dtype=np.uint8, shape=(n, 152)),
            'state': np.lib.format.open_memmap(root/f'{split}-state.npy', mode='w+', dtype=np.uint8, shape=(n, 3)),
            'target': np.lib.format.open_memmap(root/f'{split}-target.npy', mode='w+', dtype=np.int16, shape=(n,)),
            'offsets': np.lib.format.open_memmap(root/f'{split}-offsets.npy', mode='w+', dtype=np.int64, shape=(n+1,)),
        }
        count, legal_count, by_month = 0, 0, Counter()
        arrays['offsets'][0] = 0
        with (root/f'{split}-records.jsonl').open('w') as records, (root/f'{split}-games.jsonl').open('w') as histories, (root/f'{split}-legal.bin').open('wb') as legal:
            for month, archive in sources.items():
                if split == 'test' and month != '2025-10' or split != 'test' and month == '2025-10':
                    continue
                quota = n//2 if split == 'train' else n//2 if split == 'validation' else n
                for game in source_games(archive):
                    gid = identity(game)
                    if split_game(gid, month) != split:
                        continue
                    if db.execute('SELECT 1 FROM accepted_games WHERE id=?', (gid,)).fetchone():
                        continue
                    block = db.execute('SELECT training_only FROM blocked_games WHERE id=?', (gid,)).fetchone()
                    if (block and (split != 'train' or not block[0])) or db.execute('SELECT 1 FROM excluded.games WHERE key=?', (gid,)).fetchone():
                        rejected['game_excluded'] += 1
                        continue
                    start = count
                    for ply, board, move in positions(game):
                        keys = position_keys(board)
                        if any(db.execute('SELECT 1 FROM heldout_keys WHERE key=?', (key,)).fetchone() for key in keys):
                            rejected['reserved_position'] += 1
                            continue
                        if split != 'train' and any(db.execute('SELECT 1 FROM old_keys WHERE key=?', (key,)).fetchone() for key in keys):
                            rejected['reference_seen_position'] += 1
                            continue
                        if any(db.execute('SELECT 1 FROM accepted_keys WHERE key=?', (key,)).fetchone() for key in keys):
                            rejected['duplicate_position'] += 1
                            continue
                        for key in set(keys):
                            db.execute('INSERT INTO accepted_keys VALUES (?, ?)', (key, split))
                        relative = encode_board(board)
                        arrays['absolute'][count] = np.packbits(absolute_encode(board).astype(np.uint8).ravel())
                        arrays['relative'][count] = np.packbits(relative[:19].astype(np.uint8).ravel())
                        arrays['state'][count] = [min(board.halfmove_clock, 100), int(relative[20, 0, 0]*2), int(board.turn)]
                        arrays['target'][count] = MOVE_IDS[move.uci()]
                        ids = np.array([MOVE_IDS[m.uci()] for m in board.legal_moves], dtype='<u2')
                        legal.write(ids.tobytes())
                        legal_count += len(ids)
                        arrays['offsets'][count+1] = legal_count
                        rel_move = relative_move(move, board.turn).uci()
                        if split == 'train':
                            vocabularies['control'].add(move.uci())
                            vocabularies['candidate'].add(rel_move)
                        # Metadata only: never use rating/time-control to select samples or models.
                        phase = 'opening' if ply < 20 else 'endgame' if len(board.piece_map()) <= 12 else 'middlegame'
                        records.write(json.dumps(dict(index=count, game_id=gid, ply=ply, fen=board.fen(),
                            move=move.uci(), month=month, phase=phase, white_elo=game.headers.get('WhiteElo'),
                            black_elo=game.headers.get('BlackElo'), time_control=game.headers.get('TimeControl')), separators=(',', ':'))+'\n')
                        count += 1
                        by_month[month] += 1
                        if count % 100000 == 0:
                            db.commit()
                            print(json.dumps(dict(stage=split, count=count, seconds=time.monotonic()-began)), flush=True)
                        if by_month[month] == quota:
                            break
                    if count > start:
                        db.execute('INSERT INTO accepted_games VALUES (?, ?)', (gid, split))
                        histories.write(json.dumps(dict(game_id=gid, initial_fen=game.board().fen(),
                            moves=[m.uci() for m in game.mainline_moves()], start=start, end=count), separators=(',', ':'))+'\n')
                    if by_month[month] == quota:
                        break
                if by_month[month] != quota:
                    raise ValueError(f'Frozen source insufficient: {split} {month} {by_month[month]}/{quota}')
        for a in arrays.values():
            a.flush()
        manifests[split] = dict(positions=count, months=dict(by_month), legal_entries=legal_count)
        db.commit()
    for kind, moves in vocabularies.items():
        atomic_json(root/f'{kind}-vocabulary.json', dict(moves=sorted(moves)))
    db.execute('PRAGMA wal_checkpoint(TRUNCATE)')
    db.close()
    files = {p.name: digest(p) for p in sorted(root.iterdir()) if p.suffix in ('.npy', '.bin', '.jsonl') or p.name.endswith('-vocabulary.json')}
    result = dict(format=DATA_FORMAT, study=STUDY, config=config, splits=manifests, files=files,
                  sources={m: dict(url=f'https://database.nikonoel.fr/lichess_elite_{m}.zip', sha256=digest(p)) for m,p in sources.items()},
                  previous_dataset_sha256=digest(old_root/'dataset.json'), exclusions_sha256=digest(exclusion_root/'exclusions.sqlite'),
                  rejected=dict(rejected), seconds=time.monotonic()-began)
    atomic_json(root/'dataset.json', result)
    return result


def preflight(root, config=None):
    root = Path(root)
    data = read_json(root/'dataset.json')
    if data['format'] != DATA_FORMAT or config is not None and data['config'] != config:
        raise ValueError('Dataset schema/config mismatch')
    for name, sha in data['files'].items():
        if Path(name).name != name or digest(root/name) != sha:
            raise ValueError('Dataset checksum mismatch: '+name)
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default='configs/cnn-improvement.json')
    p.add_argument('--root', required=True)
    p.add_argument('--archives', required=True)
    p.add_argument('--old-root', required=True)
    p.add_argument('--exclusion-root', required=True)
    a = p.parse_args()
    print(json.dumps(prepare(read_json(a.config), a.root, a.archives, a.old_root, a.exclusion_root)))


if __name__ == '__main__':
    main()
