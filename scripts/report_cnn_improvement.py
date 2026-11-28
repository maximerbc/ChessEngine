"""Render the actual campaign receipts as a private research report and SVG curves."""
import argparse
import json
from pathlib import Path

from chessengine.common import read_json
from chessengine.elite_data import atomic_json


def curves(output,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter,MaxNLocator
    histories={k:read_json(output/k/'metrics.json')['history'] for k in ('control','candidate')}
    colors={'control':'#2463a4','candidate':'#bd4b18'}
    fig,axes=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
    for kind,history in histories.items():
        epochs=[r['epoch'] for r in history]
        axes[0].plot(epochs,[r['validation']['top1'] for r in history],color=colors[kind],label=kind.title(),linewidth=2)
        axes[1].plot(epochs,[r['validation']['legal_cross_entropy'] for r in history],color=colors[kind],label=kind.title()+' validation',linewidth=2)
        axes[1].plot(epochs,[r['training_audit']['legal_cross_entropy'] for r in history],color=colors[kind],label=kind.title()+' frozen training',linestyle='--')
    axes[0].set(title='Validation move agreement',ylabel='Legal top-1 agreement',ylim=(0,.45))
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1].set(title='Frozen training and validation error',ylabel='Legal cross-entropy',ylim=(0,None))
    for ax in axes:
        ax.set_xlabel('Completed epoch')
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=.2)
        ax.spines[['top','right']].set_visible(False)
        ax.legend(fontsize=8,frameon=False)
    fig.savefig(path)
    fig.savefig(path.with_suffix('.png'),dpi=150)
    plt.close(fig)


def report(output,destination,costs=None):
    output,destination=Path(output),Path(destination)
    destination.mkdir(parents=True,exist_ok=True)
    final=read_json(output/'final.json') if (output/'final.json').exists() else None
    results={k:read_json(output/k/'complete.json') for k in ('control','candidate') if (output/k/'complete.json').exists()}
    parity={k:read_json(output/(k+'-parity.json')) for k in ('control','candidate') if (output/(k+'-parity.json')).exists()}
    evidence=dict(study='cnn-generalization-20261126',final=final,training=results,parity=parity,
                  costs=read_json(costs) if costs else None,status='complete' if final else 'incomplete')
    atomic_json(destination/'evidence.json',evidence)
    lines=['# CNN generalization improvement','',
           'One seed, one short reference control and one combined residual candidate. Human-move agreement is the endpoint; playing strength was not measured.','']
    if final:
        label='Confirmed improvement' if final['improved'] else 'No confirmed improvement'
        ci=final['paired_game_bootstrap_95']
        lines += [f"{label}: validation selected **{final['winner']}**. Fresh-final top-1 was **{final['metrics']['top1']:.2%}**, versus **{final['reference_metrics']['top1']:.2%}** for the existing reference checkpoint.",
                  f"Paired whole-game bootstrap 95% interval for the difference: **{ci[0]*100:+.2f} to {ci[1]*100:+.2f} percentage points**, over {final['source_games']} games.",'',
                  '| Predictor | Top-1 | Top-3 | Top-5 | Target coverage | Full CE | Legal CE |',
                  '|---|---:|---:|---:|---:|---:|---:|']
        for name,key in [('Winner','metrics'),('Existing reference','reference_metrics')]:
            m=final[key]
            lines.append(f"| {name} | {m['top1']:.2%} | {m['top3']:.2%} | {m['top5']:.2%} | {m['target_coverage']:.3%} | {m['full_cross_entropy']:.4f} | {m['legal_cross_entropy']:.4f} |")
    else:
        lines += ['The campaign is incomplete; no confirmatory improvement claim is available.','']
    lines += ['', '## Training and selection','']
    for kind,r in results.items():
        best=r['best']
        lines += [f"- {kind}: {r['completed_epochs']}/{r['planned_max_epochs']} maximum epochs; selected epoch {best['epoch'] if best else 'none'}; status {r['status']}; elapsed {r['elapsed']/60:.1f} minutes."]
    if len(results)==2:
        curves(output,destination/'curves.svg')
        lines += ['', '![Actual validation and frozen training curves](curves.svg)','']
    lines += ['## Interpretation','',
              'The candidate bundles AdamW, dropout, learning-rate decay, legal-mask training, player-relative state inputs, a residual backbone and broader human-game sampling. This comparison does not identify individual causal contributions. The control receives a shorter training allocation. One seed does not establish seed robustness.',
              '', 'Online training objectives differ between recipes. Frozen training/validation metrics provide the comparable diagnostics. Cross-entropy excludes unrepresented targets; coverage and top-k count misses explicitly. Final subgroup metrics and all identities are in evidence.json.',
              '', 'The masked candidate has higher full-vocabulary cross-entropy because illegal logits are unconstrained by its training objective. Its legal cross-entropy is the relevant conditional diagnostic. Raw full-softmax probabilities should not be presented as calibrated legal-move probabilities.',
              '', 'The reference reproduction and released demo remain unchanged. No push, deployment or promotion was performed.']
    if parity:
        lines += ['', '## Inference verification','']
        for kind,p in parity.items():
            lines.append(f"- {kind}: NumPy/PyTorch parity {'passed' if p['passed'] else 'failed'} on {p['samples']} validation samples. NumPy forward-pass median {p['numpy_inference_median_ms']:.2f} ms, p95 {p['numpy_inference_p95_ms']:.2f} ms on the local CPU; encoding and move filtering are outside these timings.")
    if evidence['costs']:
        c=evidence['costs']
        lines += ['', '## Costs and operational failure','',
                  f"Posted charges: US${c['posted_total_usd']:.4f}, with retrieval charges still pending at the billing read. The inclusive conservative bound is **C${c['conservative_inclusive_cad']:.2f} / C${c['cap_cad']:.2f}**, using C$2 per US$ and recovery/storage allowances. This is not a final CAD invoice.",
                  f"Training took {c['training_seconds']/60:.1f} minutes. The original Pod remained allocated after training for approximately {c['post_training_idle_hours_inferred']:.2f} hours, inferred from posted GPU charges and the completion receipt, until its watchdog deadline. This avoidable idle allocation caused most of the expense. The preflight training forecast excluded that idle time.",
                  'The completion-stop defect was corrected after this run: the orchestrator now verifies durable checkpoints and signals the independent watchdog to stop compute automatically. Regression tests cover completion without an active operator and rejection of corrupt checkpoint acknowledgements. These changes did not alter the trained weights or final evaluation.',
                  'CPU retrieval failed because its host rejected the existing volume mount; the original GPU host had no free GPU. A short-lived same-data-center retrieval Pod copied the artifacts without restarting training. All campaign Pods and its network volume were deleted after local archive and per-file checksum verification.',
                  'Detailed charges, allowances and resource identities are preserved in evidence.json, costs.json and execution.json.']
    (destination/'report.md').write_text('\n'.join(lines)+'\n')
    return evidence


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True)
    p.add_argument('--destination',required=True)
    p.add_argument('--costs')
    a=p.parse_args()
    print(json.dumps(report(a.output,a.destination,a.costs)))
