"""Stage the owner-authorized residual CNN and publish only aggregate study evidence."""
import argparse
import html
import json
from pathlib import Path
import shutil
import tempfile

from .cnn_improve import STUDY, schema
from .cnn_release import CHECKPOINT, DATASET, AUTHORIZATION, PlayableResidualPolicy
from .common import digest, read_json, write_json


def public_report(root, destination):
    root, destination = Path(root), Path(destination)
    output = root/'outputs'
    final = read_json(output/'final.json')
    training = {k:read_json(output/k/'complete.json') for k in ('control','candidate')}
    histories = {k:read_json(output/k/'metrics.json')['history'] for k in training}
    parity = {k:read_json(output/(k+'-parity.json')) for k in training}
    evidence = dict(study=STUDY, status='complete', final=final, training=training,
        history=histories, parity=parity, data_audit=read_json(root/'data-audit.json'),
        costs=read_json(root/'costs.json'),
        interpretation='One-seed human-move agreement; no Elo, playing-strength or isolated causal claim.',
        baseline='Frozen 100-epoch reference reproduction (48ca10fa...), not the earlier 800k-position playable CNN.')
    destination.mkdir(parents=True, exist_ok=True)
    for name in ('curves.svg','protocol.md'):
        shutil.copyfile(root/name, destination/name)
    write_json(destination/'evidence.json', evidence)
    m, reference = final['metrics'], final['reference_metrics']
    ci = final['paired_game_bootstrap_95']
    rows = ''.join(f'<tr><th>{name}</th><td>{m[key]:.2%}</td><td>{reference[key]:.2%}</td></tr>'
                   for name,key in [('Top-1','top1'),('Top-3','top3'),('Top-5','top5')])
    phases = ''.join(f'<tr><th>{phase.title()}</th><td>{final["subgroups"]["winner"]["phase:"+phase]["positions"]:,}</td>'
                     f'<td>{final["subgroups"]["winner"]["phase:"+phase]["top1"]:.2%}</td></tr>'
                     for phase in ('opening','middlegame','endgame'))
    costs = evidence['costs']
    document = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Residual CNN move prediction</title>
<style>body{{max-width:960px;margin:2rem auto;padding:1rem;font:17px/1.6 system-ui;color:#252922;background:#faf8f4}}img{{width:100%;height:auto}}table{{border-collapse:collapse;width:100%}}td,th{{text-align:left;padding:.55rem;border-bottom:1px solid #ccc}}.hash{{overflow-wrap:anywhere;font:12px monospace}}@media(max-width:600px){{table{{font-size:13px}}}}</style>
<nav><a href="/research">Research</a></nav><h1>Residual CNN move prediction</h1>
<p>The Direct-Move CNN uses a compact residual model trained on 2,500,000 unique elite-human positions across two months. One seed (42); checkpoint selection used a separate 100,000-position validation set. Epoch 18 was selected; training stopped after epoch 24.</p>
<p>A fresh 100,000-position final test from 1,367 independent games was evaluated once after the winner was frozen. The improved predictor reached <strong>{m['top1']:.2%} top-1 agreement</strong>. The paired whole-game bootstrap 95% interval for the gain was <strong>+{ci[0]*100:.2f} to +{ci[1]*100:.2f} percentage points</strong> (2,000 resamples).</p>
<p><strong>Human-move agreement is not playing strength or Elo.</strong> This is one seed, and the combined recipe does not isolate which individual changes caused the gain.</p>
<table aria-label="Fresh final move agreement"><thead><tr><th>Agreement</th><th>Residual CNN</th><th>Reference reproduction</th></tr></thead><tbody>{rows}</tbody></table>
<p>The comparison checkpoint is the separately frozen 100-epoch, 2.5-million-position reference reproduction, not the earlier 800k-position playable CNN. Historical three-seed evidence for that earlier model remains in <a href="/research?study=elite-pytorch-baseline-20261124">its original study</a>.</p>
<h2>What changed</h2><p>The combined recipe adds validation-selected checkpoints, AdamW, modest dropout, learning-rate decay, legal-move masking during training, a 21-plane player-relative representation with chess state/history, and a four-block residual backbone. The short reference control used the same training observations and achieved {training['control']['best']['validation']['top1']:.2%} validation agreement; the candidate achieved {training['candidate']['best']['validation']['top1']:.2%}. The control received a shorter training allocation.</p>
<img src="curves.svg" alt="Actual validation agreement and frozen training versus validation legal cross-entropy for the control and residual candidate">
<h2>Game phase</h2><table aria-label="Final agreement by game phase"><thead><tr><th>Phase</th><th>Positions</th><th>Top-1</th></tr></thead><tbody>{phases}</tbody></table>
<h2>Inference and limitations</h2><p>The model ranks represented legal moves directly, with NumPy inference and no search or position-value head. The encoder preserves player-relative pieces, original side to move, castling rights, en passant, halfmove clock and original-history repetition state. Both colors, promotions and automatic draw claims retain the full supplied game history.</p>
<p>Displayed probabilities normalize over represented legal moves; they are model preferences, not calibrated probabilities of human choices or winning chances. Inference-only renormalization does not change top-k rankings. Illegal logits were not trained by the masked objective, so its full-vocabulary cross-entropy is not a comparable calibration result. A position with no represented legal move reports an explicit limitation rather than substituting an engine.</p>
<p>Final target coverage: {m['target_coverage']:.3%}; reference coverage: {reference['target_coverage']:.3%}. Both models passed NumPy/PyTorch parity on 64 validation samples. The residual NumPy forward pass had a local median of {parity['candidate']['numpy_inference_median_ms']:.2f} ms; this excludes encoding and move filtering.</p>
<h2>Costs and preserved failures</h2><p>Conservative inclusive bound: C${costs['conservative_inclusive_cad']:.2f} within the C${costs['cap_cad']:.2f} campaign cap, including pending recovery allowances. Most cost came from avoidable post-training idle GPU allocation until the watchdog deadline. A completion acknowledgement now stops compute after checkpoint verification; the fix was tested after this run without changing weights or results. A failed CPU-volume recovery and a short GPU retrieval are included. Campaign resources were deleted after a checksummed local backup.</p>
<p class="hash">Residual checkpoint SHA-256: {html.escape(final['winner_checkpoint_sha256'])}<br>Reference reproduction SHA-256: {html.escape(final['reference_checkpoint_sha256'])}</p>
<p><a href="evidence.json">Aggregate evidence and subgroup results</a> · <a href="protocol.md">Frozen experiment protocol</a></p></html>'''
    (destination/'index.html').write_text(document)
    return evidence


def stage(root, repository='.'):
    root, repository = Path(root), Path(repository)
    output = root/'outputs'
    chosen, final = read_json(output/'winner.json'), read_json(output/'final.json')
    completed = read_json(output/'candidate/complete.json')
    parity, audit = read_json(output/'candidate-parity.json'), read_json(root/'data-audit.json')
    checkpoint = output/'candidate/selected.npz'
    if (chosen.get('winner') != 'candidate' or chosen.get('selection') != 'validation-only'
            or chosen.get('selected_checkpoint_sha256') != CHECKPOINT
            or final.get('winner_checkpoint_sha256') != CHECKPOINT or final.get('dataset_sha256') != DATASET
            or final.get('improved') is not True or final['metrics']['positions'] != 100000
            or final['paired_game_bootstrap_95'][0] <= 0 or completed.get('best',{}).get('epoch') != 18
            or completed.get('status') not in ('complete','early-stopped') or digest(checkpoint) != CHECKPOINT
            or completed.get('checkpoint_sha256') != CHECKPOINT
            or digest(output/'candidate/best.pt') != completed.get('torch_checkpoint_sha256')
            or parity.get('passed') is not True or parity.get('checkpoint_sha256') != CHECKPOINT
            or audit.get('passed') is not True or audit.get('dataset_sha256') != DATASET
            or digest(root/'dataset.json') != DATASET):
        raise ValueError('Residual CNN selection/data/final/parity gate failed')
    policy = PlayableResidualPolicy(checkpoint)
    report_dir = repository/'docs/experiments'/STUDY
    public_report(root, report_dir)
    gate = dict(schema='human-residual-release-gate-v1', study=STUDY, passed=True, seed=42,
        checkpoint_sha256=CHECKPOINT, dataset_sha256=DATASET,
        vocabulary_sha256=policy.metadata['vocabulary_sha256'], selected_epoch=18,
        selection='validation-only', validation_winner='candidate',
        final_test_positions=100000, final_top1=final['metrics']['top1'],
        final_top1_difference_95=final['paired_game_bootstrap_95'],
        reference_checkpoint_sha256=final['reference_checkpoint_sha256'],
        data_audit_passed=True, cpu_numpy_export_verified=True, chosen_moves_match=True,
        final_evidence_sha256=digest(report_dir/'evidence.json'), parity_sha256=digest(output/'candidate-parity.json'))
    directory = repository/'artifacts/models'
    manifest = read_json(directory/'manifest.json')
    if manifest.get('release_version') not in {7,9}:
        raise ValueError('Replacement requires the three-opponent release')
    from .release_lineup import load_three_approaches
    with tempfile.TemporaryDirectory() as temporary:
        bundle = Path(temporary)
        value = manifest['models'][0]
        shutil.copyfile(directory/value['file'], bundle/value['file'])
        shutil.copyfile(checkpoint, bundle/'elite-policy.npz')
        write_json(bundle/'elite-policy-gate.json', gate)
        manifest['models'][1].update(architecture=schema(policy.moves), sha256=CHECKPOINT,
            gate_sha256=digest(bundle/'elite-policy-gate.json'), dataset_sha256=DATASET,
            evidence_id=STUDY, documentation_path='/research?study='+STUDY, authorization_id=AUTHORIZATION)
        manifest['release_version'] = 9
        load_three_approaches(manifest, bundle)
        for name in ['elite-policy.npz','elite-policy-gate.json']:
            shutil.copyfile(bundle/name, directory/name)
        write_json(directory/'manifest.json', manifest)
    write_json(repository/'web/public/models/manifest.json', manifest)
    return gate


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', required=True)
    p.add_argument('--repository', default='.')
    a = p.parse_args()
    print(json.dumps(stage(a.root, a.repository)))
