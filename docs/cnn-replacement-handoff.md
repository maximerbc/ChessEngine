# Playable residual CNN replacement

The owner authorized publishing the completed residual CNN in the public repository on 2026-11-28. Manifest v9 replaces only the Direct-Move CNN checkpoint. Classical, Augmented Supervised, the default, and shared search budgets retain their existing identities and settings. This branch does not deploy or merge itself.

The seed-42 checkpoint was selected at epoch 18 using separate validation data. On the fresh 100,000-position final set, top-1/top-3/top-5 human-move agreement is 39.401% / 66.469% / 78.196%. These are move-imitation results, not playing-strength evidence. The 26.106% comparison is a separately frozen reference reproduction, not the earlier playable 800k-position model.

Runtime uses NumPy, ranks represented legal moves, and exposes that denominator for displayed probabilities. Full histories and automatic draw claims remain intact. A vocabulary miss produces an explicit recoverable limitation; no substitute engine plays the move.

The completed study's [aggregate evidence](experiments/cnn-generalization-20261126/evidence.json), [report](experiments/cnn-generalization-20261126/index.html), frozen protocol, data audit and costs are committed. The original completion report records the pre-promotion state. This handoff records the later release authorization. The old model and exact v7 manifest are preserved under `artifacts/research/cnn-release-v7/`; its original research results remain historical.

To reproduce staging from the locally retained campaign outputs:

```sh
PYTHONPATH=src python -m chessengine.cnn_promotion --root runs/cnn-generalization-20261126 --repository .
PYTHONPATH=src python -m chessengine.research_catalog
```

Run staging only in a review checkout. It validates the fixed checkpoint/data identities, validation selection, fresh-final gate, and export parity before replacing the bundle. Training data and resumable training checkpoints are not published. The research training environment is pinned separately in `requirements-reference-cnn.txt`; production inference has no Torch dependency.

Rollback: restore all files from the archived v7 bundle into `artifacts/models/`, copy its manifest to `web/public/models/manifest.json`, and republish the research catalogue. Verify the API and website together before a separately authorized deployment.

Docker is unavailable on this development machine; container builds remain a CI check. No new training or paid compute was launched for this replacement.
