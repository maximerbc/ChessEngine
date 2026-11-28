# CNN generalization improvement — frozen protocol

Authorized: one seed-42 short control and one bundled residual candidate, C$10
inclusive ceiling (C$8 operating, C$2 contingency), research delivery only.
This is separate from the completed reference-cnn-20261126 reproduction. No
release-manifest edits, promotion, push, visibility changes or deployment.

## Data

Freeze Elite September/November 2025 for 1.25M unique training positions and 50k
validation positions per month; October 2025 provides 100k fresh final positions.
Game identity is the existing hash of initial FEN plus complete UCI move sequence.
For September/November, game-id integer modulo ten equal to zero means validation;
all other games train. October games are final-test-only. Process sorted archive
members, games and mainline moves in source order, training before validation/test.
Do not replace exhausted months. Freeze source and dataset hashes before GPU use.

Exclude prior scalar/Stockfish corpora and reserved evaluation games/positions
using the historical exclusion index. Keep prior elite validation/test and reference
audit games/positions out of training. All existing reference training/audit games
and positions are excluded from the new validation/final splits. Deduplicate all
observations by absolute and rank-reflected/color-swapped keys, retaining castling
and legal en-passant state and conservatively ignoring clocks/repetition for leakage.
Keep complete original source-game histories with sampled ply indices. Automatically
take claimable draws, consistently with existing inference. Position weighting is
uniform across the accepted unique observations. Store ratings/time control as
analysis metadata only. Phase: first 20 plies opening, otherwise <=12 pieces endgame,
otherwise middlegame. Missing metadata is explicitly unknown.

## Recipes

Control: unchanged reference two-convolution/256-dense architecture; absolute 13
planes, training-observed absolute UCI vocabulary, Adam 1e-4, batch 64, full-softmax
cross-entropy, clipping norm one. Fresh seed 42. Maximum 15 epochs.

Candidate: fresh seed 42, original side-to-move recorded, rank-reflected/player-relative
piece planes and labels for Black; files and promotion identities preserved. Twelve
piece planes, legal destinations, original turn, four relative castling planes,
en-passant square, halfmove clock clipped at 100 divided by 100, and current-position
repetition count clipped at three mapped to 0/0.5/1: 21 planes. Repetition uses original
move history. A 64-channel 3x3 stem and four two-convolution residual blocks use batch
normalization/ReLU; 1x1 head to 16 channels, flatten, dense 256, dropout .1, output
logits. No spatial pooling removes square identity. AdamW 3e-4, weight decay 1e-4
except biases/normalization, batch 256, clipping norm one. Maximum 40 epochs.

Candidate loss is -log(exp(z_target)/sum_legal exp(z_move)); illegal logits are
masked before cross-entropy. This changes gradients; inference-only renormalization
cannot change rankings. Vocabulary uses only training targets, sorted and hashed.
Both recipes use exactly the same accepted observations. No inherited weights,
teacher labels, search, attention, metadata-conditioned inputs or augmentation.
Torch 2.3.1, NumPy 1.26.4, chess 1.10.0, FP32 with TF32 disabled. Accelerator bitwise
determinism is not claimed. CPU resume must match uninterrupted training.

## Selection and diagnostics

Evaluate validation and fixed seed-42 25k training observations in eval mode after
every epoch. Record full/represented-legal CE, target coverage, legal top-1/3/5 and
unsupported rate, separately from online training objective. CE denominators include
represented targets only; coverage failures count as incorrect for top-k. Save every
epoch, best state and resumable optimizer/scheduler/RNG/sampler cursor.

Selection lexicographically maximizes legal top-1, minimizes legal CE, then chooses
the earlier epoch. Candidate LR halves after two consecutive epochs without strictly
lower validation legal CE (minimum 1e-6). Stop after six epochs without selection
improvement, after at least ten completed epochs. An earlier epoch can still win.
Between recipes exact top-1/CE ties favor control. Do not change recipes or add runs
after observing results. A budget-interrupted run is incomplete, not a valid winner.

Freeze the validation winner before a single fresh-final evaluation. Compare only
that winner with the existing frozen reference checkpoint on identical final rows.
Report all top-k/coverage/CE metrics and paired whole-game bootstrap top-1 difference
(2,000 seed-42 resamples, ratio of summed successes to sampled positions). Confirm
improvement only if the 95% difference interval is entirely positive. Report subgroup
counts and metrics for month/phase/current-player-rating/time-control. One seed does
not establish seed robustness; unequal control/candidate training allocations and
bundled changes prevent causal attribution. No Elo or playing-strength claim.

## Cost, execution and waiting

Prepare code, data, tests, audit, hashes, packaging and orchestration locally before
renting a GPU. Allocate C$0.50 setup/benchmark, C$1.50 control, C$5 candidate, C$1
evaluation/storage/transfer, C$2 contingency. Check live account/project spend and
current price; use an inclusive C$2/US$ bound. Benchmark each recipe once and forecast
maximum epochs with 50% throughput margin plus checkpoint/evaluation allowance.
Reject a stage forecast exceeding its allocation. No automatic retry or seed sweep.

Use one Secure Cloud GPU and a same-data-center network volume. Arm an independent
container-entrypoint shutdown watchdog before environment setup, with an initial
setup deadline and absolute operating deadline. Host monitoring is an additional
control-plane guard. Each training stage has a separate checkpoint/exit deadline
and subprocess timeout. Stop promptly on failure; outputs remain on the volume.

Once the prepared training campaign launches, stop implementation and unrelated
work and wait for completion. During this wait perform only completion/failure/cost
monitoring and necessary budget enforcement. Do not run tests, edit code, add
experiments or work on the website. Resume winner freeze, final evaluation, parity,
backup verification, cost reporting and cleanup only after training ends.

Verify local checksummed backups before removing the new Pod and its volume. Never
change unrelated evolutionary resources. Preserve meaningful failures and negative
or inconclusive outcomes. Budget includes idle/setup/storage/transfer; contingency
is for preservation/cleanup, not extra training.

## Sources frozen before measurements

- Existing reference evidence: docs/experiments/reference-cnn-20261126/evidence.json.
- AdamW: https://arxiv.org/abs/1711.05101 (decoupled weight decay).
- Maia-2: https://www.cs.toronto.edu/~ashton/pubs/maia2-neurips2024.pdf (human move
  agreement and residual/skill-aware architecture context; this is not a reproduction).
- Elite source: https://database.nikonoel.fr/ (month archives).
