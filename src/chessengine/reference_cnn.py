"""Observed-vocabulary reproduction of Skripkon's direct human-move CNN.

V2 is deliberately separate from the immutable 4208-class elite-human-cnn-v1.
The persisted mapping, not process set order, owns inference identities.
"""
import json
from pathlib import Path
import time

import chess
import numpy as np

from .common import digest, json_hash

REFERENCE = '97238ead1892adca5e8626c568cd8129d5993ee9'
STUDY = 'reference-cnn-20261126'
FORMAT = 'elite-human-cnn-v2'
ENCODER = 'absolute-13-legal-destinations-v1'
STRATEGY = 'direct-policy-v1'


class VocabularyMiss(ValueError):
    """Legal position, but the learned vocabulary represents no legal action."""


def encode_board(board):
    x = np.zeros((13, 8, 8), dtype=np.float32)
    for square, piece in board.piece_map().items():
        x[piece.piece_type - 1 + (0 if piece.color else 6), square // 8, square % 8] = 1
    for move in board.legal_moves:
        x[12, move.to_square // 8, move.to_square % 8] = 1
    return x


def schema(moves):
    return dict(format=FORMAT, encoder=ENCODER, classes=len(moves), vocabulary_sha256=json_hash(moves),
                channels=[64, 128], hidden=256, reference_commit=REFERENCE, label_source='human-played-move')


def build_policy(classes):
    import torch.nn as nn

    class ChessModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(13, 64, kernel_size=3, padding=1)
            self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
            self.flatten = nn.Flatten()
            self.fc1 = nn.Linear(8 * 8 * 128, 256)
            self.fc2 = nn.Linear(256, classes)
            self.relu = nn.ReLU()
            nn.init.kaiming_uniform_(self.conv1.weight, nonlinearity='relu')
            nn.init.kaiming_uniform_(self.conv2.weight, nonlinearity='relu')
            nn.init.xavier_uniform_(self.fc1.weight)
            nn.init.xavier_uniform_(self.fc2.weight)

        def forward(self, x):
            x = self.relu(self.conv1(x))
            x = self.relu(self.conv2(x))
            return self.fc2(self.relu(self.fc1(self.flatten(x))))

    return ChessModel()


def export_policy(model, path, moves, metadata):
    arrays = {name: value.detach().cpu().numpy().astype(np.float32)
              for name, value in model.state_dict().items()}
    if not all(np.isfinite(a).all() for a in arrays.values()):
        raise ValueError('Nonfinite reference CNN export')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix('.tmp').open('wb') as out:
        np.savez_compressed(out, metadata=np.array(json.dumps({**metadata, **schema(moves),
                            'kind': 'human-move-policy'}, sort_keys=True)),
                            moves=np.array(moves), **arrays)
    path.with_suffix('.tmp').replace(path)


class NumpyReferencePolicy:
    def __init__(self, path):
        self.checkpoint_id = digest(path)
        with np.load(path, allow_pickle=False) as archive:
            self.metadata = json.loads(str(archive['metadata']))
            self.moves = archive['moves'].tolist()
            if (not isinstance(self.moves, list) or not self.moves or len(set(self.moves)) != len(self.moves)
                    or any(not isinstance(m, str) or chess.Move.from_uci(m) == chess.Move.null()
                           for m in self.moves)):
                raise ValueError('Invalid reference move vocabulary')
            if any(self.metadata.get(k) != v for k, v in schema(self.moves).items()):
                raise ValueError('Reference CNN schema/vocabulary mismatch')
            if self.metadata.get('kind') != 'human-move-policy':
                raise ValueError('Reference CNN kind mismatch')
            shapes = {'conv1.weight': (64, 13, 3, 3), 'conv1.bias': (64,),
                      'conv2.weight': (128, 64, 3, 3), 'conv2.bias': (128,),
                      'fc1.weight': (256, 8192), 'fc1.bias': (256,),
                      'fc2.weight': (len(self.moves), 256), 'fc2.bias': (len(self.moves),)}
            if set(archive.files) != {'metadata', 'moves', *shapes}:
                raise ValueError('Reference CNN unexpected arrays')
            self.arrays = {}
            for name, shape in shapes.items():
                a = archive[name]
                if a.shape != shape or a.dtype != np.float32 or not np.isfinite(a).all():
                    raise ValueError('Invalid reference CNN arrays')
                self.arrays[name] = a.copy()

    def logits(self, x):
        from .elite_policy import convolution
        if x.shape != (13, 8, 8) or not np.isin(x, [0, 1]).all():
            raise ValueError('Expected binary 13-plane input')
        a = self.arrays
        x = np.maximum(convolution(x, a['conv1.weight'], a['conv1.bias']), 0)
        x = np.maximum(convolution(x, a['conv2.weight'], a['conv2.bias']), 0)
        x = np.maximum(a['fc1.weight'] @ x.ravel() + a['fc1.bias'], 0)
        out = np.einsum('mh,h->m', a['fc2.weight'], x, optimize=False) + a['fc2.bias']
        if not np.isfinite(out).all():
            raise ValueError('Nonfinite reference CNN logits')
        return out

    def probabilities(self, x):
        logits = self.logits(x)
        probabilities = np.exp(logits - logits.max())
        return probabilities / probabilities.sum()

    def rank(self, board):
        if board.is_game_over(claim_draw=True):
            return []
        probabilities = self.probabilities(encode_board(board))
        legal = {m.uci() for m in board.legal_moves}
        ranked = [dict(move=self.moves[int(i)], probability=float(probabilities[i]))
                  for i in np.argsort(probabilities)[::-1] if self.moves[int(i)] in legal]
        if not ranked:
            raise VocabularyMiss('This position has no legal move in the CNN training vocabulary.')
        return ranked

    def choose(self, board):
        ranked = self.rank(board)
        return ranked[0]['move'] if ranked else None

    def analyze(self, board):
        start = time.perf_counter()
        ranked = self.rank(board)
        move = ranked[0]['move'] if ranked else None
        resulting = board.copy(stack=True)
        if move:
            resulting.push_uci(move)
        return dict(best_move=move, move=move, resulting_fen=resulting.fen(),
                    terminal=resulting.result(claim_draw=True) if resulting.is_game_over(claim_draw=True) else None,
                    value=None, position_value=None, mate_score=False, value_perspective=None,
                    depth=None, nodes=None, simulations=None, search=None, pv=[],
                    elapsed_ms=(time.perf_counter() - start) * 1000, strategy=STRATEGY,
                    root_rankings=ranked, probability_scope='full-vocabulary',
                    explanation=dict(raw_value=None, feature_version=None, piece_counts={},
                        side_to_move='white' if board.turn else 'black', label_source='elite human games'))


def validate_release(row, policy, directory):
    from .demo_models import local_file
    if (row.get('architecture') != schema(policy.moves) or row.get('evidence_id') != STUDY
            or row.get('kind') != 'human-move-policy' or row.get('search') != {'strategy': STRATEGY}
            or row.get('experimental') is not True or row.get('qualified') is not False
            or row.get('strength_status') != 'not-established'
            or row.get('authorization_id') != 'user-20261126-reference-cnn-replacement'
            or row.get('dataset_sha256') != policy.metadata.get('dataset_sha256')
            or policy.metadata.get('study') != STUDY or policy.metadata.get('seed') != 42
            or policy.metadata.get('epoch') != 100 or policy.metadata.get('training_positions') != 2500000):
        raise ValueError('Reference CNN release identity mismatch')
    gate_path = local_file(directory, row.get('gate_file'))
    if digest(gate_path) != row.get('gate_sha256'):
        raise ValueError('Reference CNN gate checksum mismatch')
    gate = json.loads(gate_path.read_text())
    if (gate.get('checkpoint_sha256') != policy.checkpoint_id or gate.get('study') != STUDY
            or gate.get('dataset_sha256') != row['dataset_sha256']
            or gate.get('vocabulary_sha256') != policy.metadata['vocabulary_sha256']
            or gate.get('completed_epochs') != 100 or gate.get('audit_positions') != 100000
            or any(gate.get(k) is not True for k in ['passed', 'audit_complete', 'export_passed', 'upstream_parity'])):
        raise ValueError('Reference CNN completion/export gate failed')
