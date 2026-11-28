"""Real residual serving, immutable identity gates and historical rollback."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import os

import chess
import numpy as np
import pytest
from fastapi.testclient import TestClient

from chessengine.api import create_app
from chessengine.cnn_improve import NumpyPolicy
from chessengine.cnn_release import CHECKPOINT, PlayableResidualPolicy
from chessengine.common import digest
from chessengine.release_lineup import load_three_approaches


@pytest.fixture(scope='module')
def policy():
    return PlayableResidualPolicy('artifacts/models/elite-policy.npz')


@pytest.mark.parametrize('fen,moves',[
    (chess.STARTING_FEN,[]), (chess.STARTING_FEN,['e2e4']),
    (chess.STARTING_FEN,['e2e4','a7a6','e4e5','d7d5']),
    ('r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1',[]),
    ('r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1',[]),
    ('4k3/P7/8/8/8/8/7p/4K3 w - - 0 1',[]),
    ('4k3/P7/8/8/8/8/7p/4K3 b - - 0 1',[]),
])
def test_actual_model_legal_predictions_and_probability_scope(policy,fen,moves):
    board=chess.Board(fen)
    for move in moves:
        board.push_uci(move)
    result=policy.analyze(board)
    ranked=result['root_rankings']
    assert result['probability_scope']=='represented-legal-moves'
    assert result['best_move']==NumpyPolicy.choose(NumpyPolicy('artifacts/models/elite-policy.npz'),board)
    assert all(chess.Move.from_uci(row['move']) in board.legal_moves for row in ranked)
    assert sum(r['probability'] for r in ranked)==pytest.approx(1)
    assert all(np.isfinite(r['probability']) and 0<=r['probability']<=1 for r in ranked)
    assert result['value'] is result['search'] is result['nodes'] is result['depth'] is None
    board.push_uci(result['best_move'])
    assert result['resulting_fen']==board.fen()


def test_api_identity_real_policy_and_history(monkeypatch):
    monkeypatch.setenv('REQUIRE_MODELS','1')
    monkeypatch.setattr('chessengine.api.Search.run',lambda *_:pytest.fail('CNN dispatched alpha-beta'))
    monkeypatch.setattr('chessengine.api.stockfish_assessment',lambda *_:{'status':'unavailable'})
    with TestClient(create_app()) as client:
        catalogue=client.get('/models').json()
        assert catalogue['default']=='supervised-1m'
        cnn=next(m for m in catalogue['models'] if m['id']=='elite-policy')
        assert cnn['checkpoint_id']==CHECKPOINT and cnn['evidence_id']=='cnn-generalization-20261126'
        request=dict(model_id='elite-policy',moves=['e2e4'])
        result=client.post('/analyze',json=request).json()
        assert result['checkpoint_id']==CHECKPOINT and result['probability_scope']=='represented-legal-moves'
        comparison=client.post('/evaluate-comparison',json=request).json()
        assert comparison['policy']['probability_scope']=='represented-legal-moves'
        assert comparison['policy']['root_rankings']==result['root_rankings']
        repeated=['g1f3','g8f6','f3g1','f6g8','g1f3','g8f6','f3g1']
        draw=client.post('/analyze',json=dict(model_id='elite-policy',moves=repeated)).json()
        assert draw['best_move'] is None and draw['terminal']=='1/2-1/2'


def test_no_represented_legal_move_is_explicit_and_unlocks_worker(monkeypatch):
    monkeypatch.setattr('chessengine.api.stockfish_assessment',lambda *_:{'status':'unavailable'})
    with TestClient(create_app()) as client:
        with monkeypatch.context() as patch:
            patch.setattr(NumpyPolicy,'rank',lambda *_:[])
            for route in ['/analyze','/evaluate-comparison']:
                result=client.post(route,json=dict(model_id='elite-policy'))
                assert result.status_code==422
                assert result.json()['detail']['code']=='policy_vocabulary_miss'
                assert result.json()['detail']['model_id']=='elite-policy'
        assert client.post('/analyze',json=dict(model_id='elite-policy')).status_code==200


@pytest.mark.parametrize('field,value',[
    ('selected_epoch',24),('selection','final-test'),('data_audit_passed',False),
    ('cpu_numpy_export_verified',False),('chosen_moves_match',False),
    ('final_test_positions',99999),('final_top1_difference_95',[0,.1]),
    ('final_top1_difference_95',[]),('final_top1_difference_95',[float('nan'),.1]),
])
def test_changed_gate_cannot_activate_model(tmp_path,field,value):
    source=Path('artifacts/models')
    manifest=json.loads((source/'manifest.json').read_text())
    for name in ['supervised-1m.npz','elite-policy.npz','elite-policy-gate.json']:
        shutil.copyfile(source/name,tmp_path/name)
    gate=json.loads((tmp_path/'elite-policy-gate.json').read_text())
    gate[field]=value
    (tmp_path/'elite-policy-gate.json').write_text(json.dumps(gate))
    manifest['models'][1]['gate_sha256']=digest(tmp_path/'elite-policy-gate.json')
    (tmp_path/'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match='gate failed'):
        create_app(tmp_path/'manifest.json')


def test_prior_playable_identity_is_loadable_and_not_relabelled():
    root=Path('artifacts/research/cnn-release-v7')
    manifest=json.loads((root/'manifest.json').read_text())
    policy=load_three_approaches(manifest,root)['elite-policy']['evaluator']
    assert manifest['release_version']==7
    assert policy.checkpoint_id=='5e6deee52407776949178f846b97ed1b02d5af964328beb632b7361b6d4b7687'
    assert policy.metadata['study']=='elite-pytorch-baseline-20261124'
    assert policy.analyze(chess.Board())['best_move']


def test_startup_and_actual_model_inference_do_not_import_torch():
    code="import sys,chess; from chessengine.api import app; from chessengine.cnn_release import PlayableResidualPolicy; p=PlayableResidualPolicy('artifacts/models/elite-policy.npz'); assert p.choose(chess.Board()); assert 'torch' not in sys.modules"
    subprocess.run([sys.executable,'-c',code],check=True,env={**os.environ,'PYTHONPATH':str(Path('src').resolve())})


def test_model_evidence_publication_matches_released_checkpoint():
    root=Path('web/public/research')
    index=json.loads((root/'studies.json').read_text())
    active=next(a for a in index['approaches'] if a['id']=='elite-policy')
    assert active['study_id']=='cnn-generalization-20261126' and active['checkpoint_id']==CHECKPOINT
    current=next(s for s in index['studies'] if s['id']==active['study_id'])
    old=next(s for s in index['studies'] if s['id']=='elite-pytorch-baseline-20261124')
    assert current['availability']=='experimental playable' and old['availability']=='research only'
    assert current['checkpoint_ids']['elite-policy']==CHECKPOINT
    assert old['checkpoint_ids']['elite-policy']!=CHECKPOINT
    gate=json.loads(Path('artifacts/models/elite-policy-gate.json').read_text())
    # Publication sanitization must preserve all metrics and identity bytes.
    assert gate['final_evidence_sha256']==digest(root/'cnn-generalization-20261126/evidence.json')
