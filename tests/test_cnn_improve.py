import copy
import json
from pathlib import Path

import chess
import chess.pgn
import numpy as np
import pytest
import torch

from chessengine.cnn_improve import (encode_board, relative_move, position_keys, build_policy,
                                      export_policy, NumpyPolicy)
from chessengine.cnn_improve_data import canonical_key, split_game, positions
from chessengine.cnn_improve_train import Inputs, train, selection_key, legal_logits
from chessengine.cnn_improve_report import bootstrap_difference, subgroup, choose_winner
from chessengine.common import digest, read_json
from chessengine.elite_policy import MOVE_IDS, encode_board as absolute_encode
from chessengine.train import trusted_load


@pytest.fixture
def tiny(tmp_path,monkeypatch):
    # Resume math is independent of filesystem/cloud-provider Git metadata latency.
    monkeypatch.setattr('chessengine.cnn_improve_train.source_commit',lambda:'unit-test-fixture')
    config = read_json(Path(__file__).parents[1]/'configs/cnn-improvement.json')
    # Unit resume/export mathematics run on the developer/CI runtime; the study config remains pinned.
    config['runtime'] = dict(torch=torch.__version__.split('+')[0], numpy=np.__version__, chess=chess.__version__)
    config['positions'] = dict(train=12, validation=8, test=8)
    config['training'].update(control_epochs=2, candidate_epochs=2, minimum_epochs=1,
                              patience=6, train_audit_positions=4, checkpoint_steps=2)
    config['candidate']['batch_size'] = 4
    config['control']['batch_size'] = 4
    b = chess.Board()
    examples = []
    for uci in ('e2e4','e7e5','g1f3','b8c6','f1b5','a7a6','b5a4','g8f6','e1g1','f8e7','f1e1','b7b5'):
        examples.append((b.copy(stack=True), chess.Move.from_uci(uci)))
        b.push_uci(uci)
    for kind in ('control','candidate'):
        moves = sorted({relative_move(m,b.turn).uci() if kind=='candidate' else m.uci() for b,m in examples})
        (tmp_path/f'{kind}-vocabulary.json').write_text(json.dumps(dict(moves=moves)))
    for split, n in config['positions'].items():
        rows = examples[:n]
        np.save(tmp_path/f'{split}-absolute.npy', np.array([np.packbits(absolute_encode(b).astype(np.uint8).ravel()) for b,m in rows]))
        np.save(tmp_path/f'{split}-relative.npy', np.array([np.packbits(encode_board(b)[:19].astype(np.uint8).ravel()) for b,m in rows]))
        np.save(tmp_path/f'{split}-state.npy', np.array([[b.halfmove_clock, int(encode_board(b)[20,0,0]*2), int(b.turn)] for b,m in rows], dtype=np.uint8))
        np.save(tmp_path/f'{split}-target.npy', np.array([MOVE_IDS[m.uci()] for b,m in rows], dtype=np.int16))
        legal = [[MOVE_IDS[m.uci()] for m in b.legal_moves] for b,_ in rows]
        np.save(tmp_path/f'{split}-offsets.npy', np.r_[0,np.cumsum([len(x) for x in legal])])
        np.concatenate(legal).astype('<u2').tofile(tmp_path/f'{split}-legal.bin')
    files = {p.name:digest(p) for p in tmp_path.iterdir()}
    (tmp_path/'dataset.json').write_text(json.dumps(dict(format='human-residual-data-v1', config=config,
        files=files, splits={s:dict(positions=n) for s,n in config['positions'].items()})))
    return config, tmp_path


def test_transform_castling_ep_promotions_and_keys():
    b = chess.Board()
    for uci in ('e2e4','a7a6','e4e5','d7d5'):
        b.push_uci(uci)
    x = encode_board(b)
    assert x[18,5,3] == 1
    assert x[14:18].all()
    assert np.all(x[13] == 1)
    b.push_uci('e5d6')
    assert canonical_key(position_keys(b)[0]) == position_keys(b)[1]
    for uci in ('e8g8','e8c8','a2b1n','h2h1q','a7a8r'):
        m = chess.Move.from_uci(uci)
        assert relative_move(relative_move(m, False), False) == m
        assert relative_move(m, False).promotion == m.promotion
    assert relative_move(chess.Move.from_uci('e8g8'), False).uci() == 'e1g1'


def test_history_draws_and_halfmove():
    b = chess.Board()
    for uci in ('g1f3','g8f6','f3g1','f6g8'):
        b.push_uci(uci)
    assert np.all(encode_board(b)[20] == .5)
    assert np.all(encode_board(chess.Board(b.fen()))[20] == 0)
    assert np.allclose(encode_board(b)[19], .04)
    for uci in ('g1f3','g8f6','f3g1','f6g8'):
        b.push_uci(uci)
    game = chess.pgn.Game.from_board(b)
    assert len(list(positions(game))) < 8  # claim is taken before its next move


def test_draw_claim_by_next_move_from_unique_current_position():
    board=chess.Board()
    # Start was seen twice; a different knight route approaches it from a new state.
    moves=['g1f3','g8f6','f3g1','f6g8','g1h3','g8h6','h3f4','h6f5',
           'f4h3','f5h6','h3g1','h6g8']
    for move in moves[:11]:
        board.push_uci(move)
    assert not board.is_repetition(2)
    assert board.can_claim_threefold_repetition()
    board.push_uci(moves[11])
    seen=[]
    for ply,b,_ in positions(chess.pgn.Game.from_board(board)):
        assert not b.is_game_over(claim_draw=True)
        seen.append(ply)
    assert 11 not in seen


def test_game_split_and_selection():
    assert split_game('0','2025-09') == 'validation'
    assert split_game('1','2025-11') == 'train'
    assert split_game('1','2025-10') == 'test'
    assert selection_key(dict(top1=.3,legal_cross_entropy=2),1) > selection_key(dict(top1=.29,legal_cross_entropy=1),1)
    assert selection_key(dict(top1=.3,legal_cross_entropy=2),1) > selection_key(dict(top1=.3,legal_cross_entropy=2),2)


def test_batch_replays_exact_inputs_and_masks(tiny):
    _, root = tiny
    b = chess.Board()
    for kind in ('control','candidate'):
        data = Inputs(root,'train',kind)
        x,y,mask = data.batch([0,1], 'cpu')
        assert mask[torch.arange(2),y].all()
        assert np.array_equal(x[0].numpy(), encode_board(b) if kind=='candidate' else absolute_encode(b))
        assert mask.sum(1).min() > 0
    logits = torch.tensor([[2.,5.,3.]], requires_grad=True)
    z = legal_logits(logits,torch.tensor([[True,False,True]]))
    torch.nn.functional.cross_entropy(z,torch.tensor([2])).backward()
    assert logits.grad[0,1] == 0
    assert z.argmax(1).item() == 2


def test_numpy_export_bn_folding_and_schema(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    model = build_policy(3)
    b = chess.Board()
    x = torch.from_numpy(encode_board(b)[None])
    model.train()
    model(torch.cat([x,x]))  # exercise non-default running statistics
    model.eval()
    path = tmp_path/'model.npz'
    export_policy(model,path,['e2e4','d2d4','g1f3'],dict(study='fixture'))
    policy = NumpyPolicy(path)
    with torch.no_grad():
        expected = model(x)[0].numpy()
    assert np.allclose(policy.logits(x[0].numpy()),expected,atol=2e-4,rtol=2e-5)
    assert policy.choose(b) in ['e2e4','d2d4','g1f3']
    with np.load(path,allow_pickle=False) as data:
        arrays = {k:data[k] for k in data.files}
    meta = json.loads(str(arrays['metadata']))
    meta['encoder'] = 'wrong'
    arrays['metadata'] = np.array(json.dumps(meta))
    np.savez(tmp_path/'bad.npz',**arrays)
    with pytest.raises(ValueError,match='schema'):
        NumpyPolicy(tmp_path/'bad.npz')
    import subprocess
    import sys
    import os
    env={**os.environ,'PYTHONPATH':str(Path(__file__).parents[1]/'src')}
    subprocess.run([sys.executable,'-c',
        'import sys; from chessengine.cnn_improve import NumpyPolicy; '
        f'p=NumpyPolicy({str(path)!r}); import chess; assert p.choose(chess.Board()); '
        'assert "torch" not in sys.modules'],env=env,check=True)


@pytest.mark.parametrize('kind',['control','candidate'])
def test_cpu_resume_and_epoch_selection(tiny,kind):
    cfg, root = tiny
    full, resumed = root/'full', root/'resumed'
    a = train(copy.deepcopy(cfg),root,kind,full)
    train(copy.deepcopy(cfg),root,kind,resumed,stop_steps=2)
    b = train(copy.deepcopy(cfg),root,kind,resumed,resume=True)
    left,right = trusted_load(full/'resume.pt'),trusted_load(resumed/'resume.pt')
    assert a['best'] == b['best']
    assert left['steps'] == right['steps']
    for key in left['model']:
        assert torch.equal(left['model'][key], right['model'][key]),key
    assert sorted(p.name for p in full.glob('epoch-*.pt')) == ['epoch-001.pt','epoch-002.pt']
    assert a['best']['epoch'] in (1,2)
    with pytest.raises(ValueError,match='explicit resume'):
        train(cfg,root,kind,full)


def test_budget_pause_without_training(tiny):
    cfg,root = tiny
    result = train(cfg,root,'candidate',root/'paused',deadline=0)
    assert result['status'] == 'budget-paused'
    assert result['completed_epochs'] == 0
    assert result['checkpoint_sha256'] is None


def test_game_bootstrap_and_subgroups():
    # All positions from a game travel together; ratios retain position weighting.
    interval=bootstrap_difference(np.array([1.,1.,-1.]),['a','a','b'],samples=1000)
    assert interval == [-1.,1.]
    rows=np.zeros((3,8))
    rows[:,2]=1
    rows[:,3]=[1,1,0]
    metadata=[dict(month='2025-10',phase='endgame',time_control=None,fen=chess.STARTING_FEN,white_elo='2500')]*3
    groups=subgroup(rows,metadata)
    assert groups['phase:endgame']['positions']==3
    assert groups['side_to_move_rating:2500+']['top1']==pytest.approx(2/3)


def test_cost_forecast_and_guard_bound():
    import importlib.util
    scripts=Path(__file__).parents[1]/'scripts'

    def load(name):
        spec=importlib.util.spec_from_file_location(name,scripts/(name+'.py'))
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    runner=load('run_cnn_improvement')
    guard=load('cnn_improvement_guard')
    config=read_json(Path(__file__).parents[1]/'configs/cnn-improvement.json')
    benches={k:dict(forecast_epoch_seconds=30) for k in ('control','candidate')}
    assert runner.forecast(config,benches,.89,1000,now=1100)['passed']
    assert not runner.forecast(config,benches,.89,1000,now=3000)['passed']
    assert guard.bounded_deadline(100,200,dict(deadline=1000))==200
    assert guard.bounded_deadline(100,200,dict(deadline=50))==50


def test_validation_winner_ties_incomplete_and_freeze(tmp_path):
    (tmp_path/'dataset.json').write_text('{}')
    out=tmp_path/'outputs'
    for kind in ('control','candidate'):
        (out/kind).mkdir(parents=True)
        (out/kind/'selected.npz').write_bytes(b'fixture')
        result=dict(status='complete',best=dict(epoch=1,validation=dict(top1=.3,legal_cross_entropy=2)),
                    dataset_sha256=digest(tmp_path/'dataset.json'))
        (out/kind/'complete.json').write_text(json.dumps(result))
    assert choose_winner(tmp_path,out)['winner']=='control'
    result['best']['validation']['top1']=.4
    (out/'candidate'/'complete.json').write_text(json.dumps(result))
    with pytest.raises(ValueError,match='already frozen'):
        choose_winner(tmp_path,out)
    (out/'winner.json').unlink()
    result['status']='budget-paused'
    (out/'candidate'/'complete.json').write_text(json.dumps(result))
    with pytest.raises(ValueError,match='Incomplete'):
        choose_winner(tmp_path,out)


def test_prepared_forecast_binds_inputs(tmp_path,monkeypatch):
    import time
    scripts=Path(__file__).parents[1]/'scripts'
    monkeypatch.syspath_prepend(str(scripts))
    import prepare_cnn_improvement as preparation
    config=read_json(Path(__file__).parents[1]/'configs/cnn-improvement.json')
    (tmp_path/'configs').mkdir()
    (tmp_path/'configs/cnn-improvement.json').write_text(json.dumps(config))
    (tmp_path/'data').mkdir()
    (tmp_path/'data/dataset.json').write_text('{}')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(preparation,'verify_package',lambda:dict(passed=True))

    def fake_run(command,**kwargs):
        assert kwargs['timeout']>0
        kwargs['stdout'].write(json.dumps(dict(forecast_epoch_seconds=30))+'\n')

    monkeypatch.setattr(preparation.subprocess,'run',fake_run)
    result=preparation.prepare('data','outputs',time.time()-10,.89)
    assert result['passed']
    assert result['dataset_sha256']==digest(tmp_path/'data/dataset.json')
    assert result['config_sha256']==digest(tmp_path/'configs/cnn-improvement.json')
    assert (tmp_path/'outputs/forecast.json').exists()


def test_verified_completion_stops_compute_without_operator(tmp_path,monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1]/'scripts'))
    import run_cnn_improvement as runner
    import cnn_improvement_guard as guard
    monkeypatch.setattr(runner.subprocess,'run',lambda *a,**k:None)
    (tmp_path/'training-complete.json').write_text('{"status":"complete"}')
    assert guard.stop_reason(tmp_path,100,1) is None
    for kind in ('control','candidate'):
        directory=tmp_path/kind
        directory.mkdir()
        for name in ('selected.npz','best.pt','resume.pt','metrics.json','epoch-001.pt'):
            (directory/name).write_bytes(b'unit-test-artifact')
        (directory/'complete.json').write_text(json.dumps(dict(status='complete',completed_epochs=1,
            checkpoint_sha256=digest(directory/'selected.npz'),torch_checkpoint_sha256=digest(directory/'best.pt'))))
    receipt=runner.seal_training_artifacts(tmp_path)
    assert receipt['passed'] and len(receipt['files'])==13
    assert guard.stop_reason(tmp_path,100,1)=='training-artifacts-verified'
    assert guard.stop_reason(tmp_path,100,101)=='budget-deadline'


def test_corrupt_artifact_cannot_acknowledge_shutdown(tmp_path,monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1]/'scripts'))
    import run_cnn_improvement as runner
    import cnn_improvement_guard as guard
    directory=tmp_path/'control'
    directory.mkdir()
    (directory/'selected.npz').write_bytes(b'corrupt')
    (directory/'complete.json').write_text(json.dumps(dict(status='complete',checkpoint_sha256='wrong')))
    with pytest.raises(ValueError,match='checksum mismatch'):
        runner.seal_training_artifacts(tmp_path)
    assert not (tmp_path/'training-artifacts-verified.json').exists()
    (tmp_path/'training-artifacts-verified.json').write_text('{')
    assert guard.stop_reason(tmp_path,100,1) is None
    (tmp_path/'job-failed.json').write_text('{}')
    assert guard.stop_reason(tmp_path,100,1)=='job-failed'
