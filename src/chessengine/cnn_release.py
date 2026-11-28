"""Manifest-v9 residual human policy: NumPy serving and evidence-bound release gate."""
import json
from pathlib import Path
import time

import numpy as np

from .cnn_improve import NumpyPolicy, STUDY, schema
from .common import digest

CHECKPOINT = '152e473119eeb5a0a1ea71aa9d12b13a8372d09b0b3ab196e34982fd950693c1'
DATASET = 'df76949641ffe15ef10b83920a32bac02538cda8584b32f8d8e2f748fb181c5e'
AUTHORIZATION = 'user-20261128-improved-cnn-playable-replacement'
STRATEGY = 'direct-policy-v1'


class VocabularyMiss(ValueError):
    """A valid nonterminal board has no legal move represented by this policy."""


class PlayableResidualPolicy(NumpyPolicy):
    def rank(self, board):
        rows = super().rank(board)
        if not rows:
            if board.is_game_over(claim_draw=True):
                return []
            raise VocabularyMiss('This position has no legal move in the CNN training vocabulary. Choose another opponent or start a new game.')
        logits = np.array([r['logit'] for r in rows], dtype=np.float64)
        probabilities = np.exp(logits-logits.max())
        probabilities /= probabilities.sum()
        return [dict(move=row['move'], probability=float(p)) for row,p in zip(rows,probabilities)]

    def analyze(self, board):
        began = time.perf_counter()
        rankings = self.rank(board)
        move = rankings[0]['move'] if rankings else None
        resulting = board.copy(stack=True)
        if move:
            resulting.push_uci(move)
        return dict(best_move=move, move=move, resulting_fen=resulting.fen(),
            terminal=resulting.result(claim_draw=True) if resulting.is_game_over(claim_draw=True) else None,
            value=None, position_value=None, mate_score=False, value_perspective=None,
            depth=None, nodes=None, simulations=None, search=None, pv=[],
            elapsed_ms=(time.perf_counter()-began)*1000, strategy=STRATEGY,
            probability_scope='represented-legal-moves', root_rankings=rankings,
            represented_legal_moves=len(rankings), total_legal_moves=board.legal_moves.count(),
            explanation=dict(raw_value=None, feature_version=None, encoder=self.metadata['encoder'],
                side_to_move='white' if board.turn else 'black', piece_counts={}, label_source='elite human games'))


def validate_release(row, policy, directory):
    if (policy.checkpoint_id != CHECKPOINT or row.get('sha256') != CHECKPOINT
            or row.get('kind') != 'human-move-policy' or row.get('search') != {'strategy': STRATEGY}
            or row.get('architecture') != schema(policy.moves) or row.get('dataset_sha256') != DATASET
            or row.get('authorization_id') != AUTHORIZATION or row.get('evidence_id') != STUDY
            or row.get('documentation_path') != '/research?study='+STUDY
            or row.get('experimental') is not True or row.get('qualified') is not False
            or row.get('strength_status') != 'not-established' or row.get('release_status') != 'experimental-playable'
            or policy.metadata.get('study') != STUDY or policy.metadata.get('dataset_sha256') != DATASET
            or policy.metadata.get('recipe') != 'candidate' or policy.metadata.get('seed') != 42
            or policy.metadata.get('epoch') != 18 or policy.metadata.get('training_positions') != 2500000
            or policy.metadata.get('selection') != 'validation-legal-top1'):
        raise ValueError('Residual CNN release identity mismatch')
    from .demo_models import local_file
    gate_path = local_file(directory, row.get('gate_file'))
    if digest(gate_path) != row.get('gate_sha256'):
        raise ValueError('Residual CNN gate checksum mismatch')
    gate = json.loads(Path(gate_path).read_text())
    interval = gate.get('final_top1_difference_95')
    valid_interval = (isinstance(interval, list) and len(interval) == 2
        and all(isinstance(v, (int,float)) and not isinstance(v, bool) and np.isfinite(v) for v in interval)
        and 0 < interval[0] <= interval[1] <= 1)
    if (gate.get('schema') != 'human-residual-release-gate-v1' or gate.get('passed') is not True
            or gate.get('study') != STUDY or gate.get('checkpoint_sha256') != CHECKPOINT
            or gate.get('dataset_sha256') != DATASET or gate.get('seed') != 42
            or gate.get('selected_epoch') != 18 or gate.get('selection') != 'validation-only'
            or gate.get('vocabulary_sha256') != policy.metadata['vocabulary_sha256']
            or gate.get('validation_winner') != 'candidate' or gate.get('final_test_positions') != 100000
            or gate.get('cpu_numpy_export_verified') is not True or gate.get('data_audit_passed') is not True
            or gate.get('chosen_moves_match') is not True or not valid_interval):
        raise ValueError('Residual CNN completion/evidence/export gate failed')
