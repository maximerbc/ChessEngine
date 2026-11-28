"""Independent dataset gate: SQL leakage joins plus original-history replay samples."""
import argparse
import bisect
import json
from pathlib import Path
import sqlite3

import chess
import numpy as np

from chessengine.cnn_improve import encode_board, position_keys
from chessengine.cnn_improve_data import preflight
from chessengine.common import digest
from chessengine.elite_data import atomic_json
from chessengine.elite_policy import MOVE_IDS, encode_board as absolute_encode


def audit(root, samples=2000):
    root = Path(root)
    manifest = preflight(root)
    db = sqlite3.connect(f'file:{root}/leakage.sqlite?mode=ro', uri=True)
    overlap = db.execute("SELECT COUNT(*) FROM accepted_keys a JOIN old_keys b ON a.key=b.key WHERE a.split!='train'").fetchone()[0]
    reserved = db.execute('SELECT COUNT(*) FROM accepted_keys a JOIN heldout_keys b ON a.key=b.key').fetchone()[0]
    blocked = db.execute("SELECT COUNT(*) FROM accepted_games a JOIN blocked_games b ON a.id=b.id WHERE a.split!='train' OR b.training_only=0").fetchone()[0]
    if overlap or reserved or blocked:
        raise ValueError('Leakage audit failed')
    checked, train_moves = 0, set()
    for split in ('train','validation','test'):
        abs_x = np.load(root/f'{split}-absolute.npy', mmap_mode='r')
        rel_x = np.load(root/f'{split}-relative.npy', mmap_mode='r')
        state = np.load(root/f'{split}-state.npy', mmap_mode='r')
        target = np.load(root/f'{split}-target.npy', mmap_mode='r')
        offsets = np.load(root/f'{split}-offsets.npy', mmap_mode='r')
        legal = np.memmap(root/f'{split}-legal.bin', mode='r', dtype='<u2')
        n = len(target)
        ids = set(np.random.default_rng(4200+checked).choice(n,min(samples,n),replace=False).tolist())
        histories = [json.loads(line) for line in (root/f'{split}-games.jsonl').open()]
        ends = [g['end'] for g in histories]
        boards = {}
        for i,line in enumerate((root/f'{split}-records.jsonl').open()):
            if i not in ids:
                continue
            row = json.loads(line)
            gidx = bisect.bisect_right(ends,i)
            game = histories[gidx]
            if gidx not in boards:
                b = chess.Board(game['initial_fen'])
                boards[gidx] = (b,0)
            b,ply = boards[gidx]
            for move in game['moves'][ply:row['ply']]:
                b.push_uci(move)
            boards[gidx] = b,row['ply']
            if b.fen() != row['fen'] or row['game_id'] != game['game_id']:
                raise ValueError('History reconstruction mismatch')
            x = encode_board(b)
            if (not np.array_equal(np.unpackbits(abs_x[i]).reshape(13,8,8), absolute_encode(b)) or
                    not np.array_equal(np.unpackbits(rel_x[i]).reshape(19,8,8), x[:19]) or
                    not np.array_equal(state[i], [min(b.halfmove_clock,100),int(x[20,0,0]*2),int(b.turn)])):
                raise ValueError('Packed encoder mismatch')
            actual = set(int(v) for v in legal[offsets[i]:offsets[i+1]])
            expected = {MOVE_IDS[m.uci()] for m in b.legal_moves}
            if actual != expected or int(target[i]) != MOVE_IDS[row['move']] or int(target[i]) not in actual:
                raise ValueError('Legal target alignment mismatch')
            if b.is_game_over(claim_draw=True):
                raise ValueError('Training observation after automatic draw claim')
            keys = position_keys(b)
            if not all(db.execute('SELECT split FROM accepted_keys WHERE key=?',(k,)).fetchone() == (split,) for k in keys):
                raise ValueError('Leakage index alignment mismatch')
            checked += 1
        if i+1 != n:
            raise ValueError('Record count mismatch')
        if split == 'train':
            train_moves = set(int(v) for v in target)
    db.close()
    result = dict(passed=True,dataset_sha256=digest(root/'dataset.json'),
        independent_history_samples=checked,reference_heldout_overlap=overlap,reserved_overlap=reserved,
        blocked_games=blocked,training_observed_move_ids=len(train_moves),sources=manifest['sources'])
    atomic_json(root/'data-audit.json',result)
    return result


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True)
    p.add_argument('--samples',type=int,default=2000)
    a=p.parse_args()
    print(json.dumps(audit(a.root,a.samples)))
