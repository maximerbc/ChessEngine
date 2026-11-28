"""Versioned player-relative residual human-move policy; Torch trains, NumPy serves."""
import json
from pathlib import Path

import chess
import numpy as np

from .common import digest, json_hash
from .elite_policy import convolution

FORMAT = 'human-residual-policy-v1'
ENCODER = 'relative-history-21-v1'
STUDY = 'cnn-generalization-20261126'


def relative_move(move, turn):
    """An involution: reflect ranks only for Black; retain promotion and files."""
    if turn == chess.WHITE:
        return move
    return chess.Move(move.from_square ^ 56, move.to_square ^ 56, promotion=move.promotion)


def relative_board(board):
    return board if board.turn == chess.WHITE else board.mirror()


def repetition_count(board):
    # Board.is_repetition uses the original move stack, not a reconstructed FEN.
    return 3 if board.is_repetition(3) else 2 if board.is_repetition(2) else 1


def encode_board(board):
    b = relative_board(board)
    x = np.zeros((21, 8, 8), dtype=np.float32)
    for sq, p in b.piece_map().items():
        x[p.piece_type - 1 + (0 if p.color else 6), sq // 8, sq % 8] = 1
    for move in b.legal_moves:
        x[12, move.to_square // 8, move.to_square % 8] = 1
    x[13] = float(board.turn)
    for i, color in enumerate((chess.WHITE, chess.BLACK)):
        x[14 + 2*i] = b.has_kingside_castling_rights(color)
        x[15 + 2*i] = b.has_queenside_castling_rights(color)
    if b.ep_square is not None:
        x[18, b.ep_square // 8, b.ep_square % 8] = 1
    x[19] = min(board.halfmove_clock, 100) / 100
    x[20] = (repetition_count(board) - 1) / 2
    return x


def position_keys(board):
    """Conservative leakage keys ignore clocks/history, retaining rules state."""
    return (' '.join(board.fen().split()[:4]),
            ' '.join(relative_board(board).fen().split()[:4]))


def schema(moves):
    return dict(format=FORMAT, encoder=ENCODER, channels=64, blocks=4, head_channels=16,
                hidden=256, classes=len(moves), vocabulary_sha256=json_hash(moves),
                kind='human-move-policy', label_source='human-played-move')


def build_policy(classes):
    import torch.nn as nn

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.c1 = nn.Conv2d(64, 64, 3, padding=1, bias=False)
            self.b1 = nn.BatchNorm2d(64)
            self.c2 = nn.Conv2d(64, 64, 3, padding=1, bias=False)
            self.b2 = nn.BatchNorm2d(64)

        def forward(self, x):
            return (x + self.b2(self.c2(self.b1(self.c1(x)).relu()))).relu()

    class Policy(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Conv2d(21, 64, 3, padding=1, bias=False)
            self.bn = nn.BatchNorm2d(64)
            self.blocks = nn.Sequential(*(Block() for _ in range(4)))
            self.head = nn.Conv2d(64, 16, 1)
            self.fc = nn.Linear(1024, 256)
            self.dropout = nn.Dropout(.1)
            self.out = nn.Linear(256, classes)
            for m in self.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                elif isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    nn.init.zeros_(m.bias)

        def forward(self, x):
            x = self.blocks(self.bn(self.stem(x)).relu())
            x = self.head(x).relu().flatten(1)
            return self.out(self.dropout(self.fc(x).relu()))

    return Policy()


def expected_shapes(classes):
    shapes = {'stem.w': (64, 21, 3, 3), 'stem.b': (64,),
              'head.w': (16, 64, 1, 1), 'head.b': (16,),
              'fc.w': (256, 1024), 'fc.b': (256,), 'out.w': (classes, 256), 'out.b': (classes,)}
    for i in range(4):
        for j in (1, 2):
            shapes[f'blocks.{i}.c{j}.w'] = (64, 64, 3, 3)
            shapes[f'blocks.{i}.c{j}.b'] = (64,)
    return shapes


def export_policy(model, path, moves, metadata):
    import torch
    from torch.nn.utils.fusion import fuse_conv_bn_eval
    model.eval()
    arrays = {}

    def add(name, layer):
        arrays[name+'.w'] = layer.weight.detach().cpu().numpy().astype(np.float32)
        arrays[name+'.b'] = layer.bias.detach().cpu().numpy().astype(np.float32)

    with torch.no_grad():
        add('stem', fuse_conv_bn_eval(model.stem, model.bn))
        for i, block in enumerate(model.blocks):
            add(f'blocks.{i}.c1', fuse_conv_bn_eval(block.c1, block.b1))
            add(f'blocks.{i}.c2', fuse_conv_bn_eval(block.c2, block.b2))
        for name in ('head', 'fc', 'out'):
            add(name, getattr(model, name))
    if not all(np.isfinite(a).all() for a in arrays.values()):
        raise ValueError('Nonfinite policy export')
    path = Path(path)
    with path.with_suffix('.tmp').open('wb') as stream:
        np.savez_compressed(stream, metadata=np.array(json.dumps({**metadata, **schema(moves)})),
                            moves=np.array(moves), **arrays)
    path.with_suffix('.tmp').replace(path)


class NumpyPolicy:
    def __init__(self, path):
        self.checkpoint_id = digest(path)
        with np.load(path, allow_pickle=False) as data:
            self.moves = data['moves'].tolist()
            if (not self.moves or len(set(self.moves)) != len(self.moves)
                    or any(chess.Move.from_uci(m) == chess.Move.null() for m in self.moves)):
                raise ValueError('Invalid policy vocabulary')
            self.metadata = json.loads(str(data['metadata']))
            if any(self.metadata.get(k) != v for k, v in schema(self.moves).items()):
                raise ValueError('Policy schema mismatch')
            shapes = expected_shapes(len(self.moves))
            if set(data.files) != {'metadata', 'moves', *shapes}:
                raise ValueError('Unexpected policy arrays')
            self.arrays = {}
            for k, shape in shapes.items():
                a = data[k]
                if a.shape != shape or a.dtype != np.float32 or not np.isfinite(a).all():
                    raise ValueError('Invalid policy tensor: ' + k)
                self.arrays[k] = a.copy()

    def logits(self, x):
        x = np.asarray(x, dtype=np.float32)
        if x.shape != (21, 8, 8) or not np.isfinite(x).all() or x.min() < 0 or x.max() > 1:
            raise ValueError('Expected relative-history-21 input')
        a = self.arrays

        def conv(name, z):
            return convolution(z, a[name+'.w'], a[name+'.b'])

        x = np.maximum(conv('stem', x), 0)
        for i in range(4):
            z = np.maximum(conv(f'blocks.{i}.c1', x), 0)
            x = np.maximum(x + conv(f'blocks.{i}.c2', z), 0)
        x = np.maximum(np.einsum('oc,chw->ohw', a['head.w'][:, :, 0, 0], x)
                       + a['head.b'][:, None, None], 0).ravel()
        x = np.maximum(a['fc.w'] @ x + a['fc.b'], 0)
        out = a['out.w'] @ x + a['out.b']
        if not np.isfinite(out).all():
            raise ValueError('Nonfinite policy logits')
        return out

    def rank(self, board):
        if board.is_game_over(claim_draw=True):
            return []
        scores = self.logits(encode_board(board))
        lookup = {m: i for i, m in enumerate(self.moves)}
        rows = [(m.uci(), float(scores[lookup[relative_move(m, board.turn).uci()]]))
                for m in board.legal_moves if relative_move(m, board.turn).uci() in lookup]
        return [dict(move=m, logit=s) for m, s in sorted(rows, key=lambda r: (-r[1], r[0]))]

    def choose(self, board):
        rows = self.rank(board)
        if not rows and not board.is_game_over(claim_draw=True):
            raise ValueError('No represented legal move')
        return rows[0]['move'] if rows else None


def main():
    """Local research comparison, retaining every supplied move in board history."""
    import argparse
    from .reference_cnn import NumpyReferencePolicy
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--reference')
    p.add_argument('--initial-fen', default=chess.STARTING_FEN)
    p.add_argument('--moves', nargs='*', default=[])
    args = p.parse_args()
    board = chess.Board(args.initial_fen)
    for move in args.moves:
        board.push_uci(move)
    policy = NumpyPolicy(args.checkpoint)
    result = dict(fen=board.fen(), policy=policy.checkpoint_id, rankings=policy.rank(board)[:5],
                  terminal=board.result(claim_draw=True) if board.is_game_over(claim_draw=True) else None)
    if args.reference:
        reference = NumpyReferencePolicy(args.reference)
        result['reference'] = dict(checkpoint=reference.checkpoint_id, rankings=reference.rank(board)[:5])
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
