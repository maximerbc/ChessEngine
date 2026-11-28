# CNN generalization improvement

One seed, one short reference control and one combined residual candidate. Human-move agreement is the endpoint; playing strength was not measured.

Confirmed improvement: validation selected **candidate**. Fresh-final top-1 was **39.40%**, versus **26.11%** for the existing reference checkpoint.
Paired whole-game bootstrap 95% interval for the difference: **+12.95 to +13.63 percentage points**, over 1367 games.

| Predictor | Top-1 | Top-3 | Top-5 | Target coverage | Full CE | Legal CE |
|---|---:|---:|---:|---:|---:|---:|
| Winner | 39.40% | 66.47% | 78.20% | 100.000% | 13.6370 | 2.0220 |
| Existing reference | 26.11% | 48.50% | 60.51% | 99.999% | 3.9668 | 3.8482 |

## Training and selection

- control: 15/15 maximum epochs; selected epoch 12; status complete; elapsed 10.0 minutes.
- candidate: 24/40 maximum epochs; selected epoch 18; status early-stopped; elapsed 13.1 minutes.

![Actual validation and frozen training curves](curves.svg)

## Interpretation

The candidate bundles AdamW, dropout, learning-rate decay, legal-mask training, player-relative state inputs, a residual backbone and broader human-game sampling. This comparison does not identify individual causal contributions. The control receives a shorter training allocation. One seed does not establish seed robustness.

Online training objectives differ between recipes. Frozen training/validation metrics provide the comparable diagnostics. Cross-entropy excludes unrepresented targets; coverage and top-k count misses explicitly. Final subgroup metrics and all identities are in evidence.json.

The masked candidate has higher full-vocabulary cross-entropy because illegal logits are unconstrained by its training objective. Its legal cross-entropy is the relevant conditional diagnostic. Raw full-softmax probabilities should not be presented as calibrated legal-move probabilities.

At study completion, the reference reproduction and released demo remained unchanged; no push, deployment or promotion had been performed. The owner subsequently authorized the playable residual replacement on 2026-11-28; see the [release handoff](../../cnn-replacement-handoff.md). The reference comparison above is the 100-epoch reproduction, not the previous 800k-position playable CNN.

## Inference verification

- control: NumPy/PyTorch parity passed on 64 validation samples. NumPy forward-pass median 0.84 ms, p95 2.42 ms on the local CPU; encoding and move filtering are outside these timings.
- candidate: NumPy/PyTorch parity passed on 64 validation samples. NumPy forward-pass median 1.67 ms, p95 3.73 ms on the local CPU; encoding and move filtering are outside these timings.

## Costs and operational failure

Posted charges: US$3.9243, with retrieval charges still pending at the billing read. The inclusive conservative bound is **C$8.40 / C$10.00**, using C$2 per US$ and recovery/storage allowances. This is not a final CAD invoice.
Training took 23.1 minutes. The original Pod remained allocated after training for approximately 3.89 hours, inferred from posted GPU charges and the completion receipt, until its watchdog deadline. This avoidable idle allocation caused most of the expense. The preflight training forecast excluded that idle time.
The completion-stop defect was corrected after this run: the orchestrator now verifies durable checkpoints and signals the independent watchdog to stop compute automatically. Regression tests cover completion without an active operator and rejection of corrupt checkpoint acknowledgements. These changes did not alter the trained weights or final evaluation.
CPU retrieval failed because its host rejected the existing volume mount; the original GPU host had no free GPU. A short-lived same-data-center retrieval Pod copied the artifacts without restarting training. All campaign Pods and its network volume were deleted after local archive and per-file checksum verification.
Detailed charges, allowances and resource identities are preserved in evidence.json and costs.json; the local execution receipt remains with the retained campaign outputs.
