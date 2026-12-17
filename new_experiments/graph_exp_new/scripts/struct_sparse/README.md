# EXP 1 — Peptides-struct: does sparser attention help the HopMasked transformer?

PART A is Optuna trial #103 (`optuna_hop_mask_struct.log`) with ordinary softmax
attention. PART B keeps that configuration and changes **only** the attention:

| variant | attention |
|---|---|
| **A**  | softmax (the #103 baseline) |
| **B1** | α-entmax, gradually sparse; fixed or learnable α per head per layer |
| **B2** | GSAT-style stochastic attention + information-bottleneck penalty ("cost per neighbour") |
| **B3** | B1 + B2 — the gate's log-mask is added to the logits, then entmax |

Seeds, epochs, optimizer, LR schedule, batch size, data, splits, evaluation and
the checkpoint rule are shared by one code path, so the attention is the only
thing that differs.

PART A runs first and is pushed on its own: it is the reference every PART B
number is judged against, and the run most likely to surface an environment
problem before ten hours of GPU time go into the variants.

**Target environment: torch 1.13.1 / python 3.10.12 / CUDA 11.7.** Everything
here is written against that, not against local torch 2.x — see
*Version compatibility* below.

## Commands

Run from `new_experiments/graph_exp_new`. The runner pins itself to physical
GPU 3 and sets `TMPDIR` to `external/tmp` (the VM's shared `/tmp` is cleaned
under running jobs).

```bash
# smoke test: 2 epochs, 1 seed, 1 tuning config per variant, not pushed
bash scripts/struct_sparse/run.sh --quick

# the real thing, one nohup call, on GPU 3 only:
#   PART A (4 seeds) -> push
#   -> PART B tuning -> PART B finals
#   -> robustness (A, B1, B2, B3) -> report -> push
mkdir -p logs/struct_sparse
CUDA_VISIBLE_DEVICES=3 nohup bash scripts/struct_sparse/run.sh \
    > logs/struct_sparse/nohup.out 2>&1 &
tail -f logs/struct_sparse/progress.txt

# later, once more GPUs are free: stop it, then resume across three GPUs
pkill -f scripts.struct_sparse.train_struct_sparse
pkill -f scripts/struct_sparse/run.sh
nohup bash scripts/struct_sparse/run.sh --gpus "0 1 3" \
    >> logs/struct_sparse/nohup.out 2>&1 &
```

**Resumability.** Two levels, so stopping the runner is cheap: a run whose
result JSON exists is skipped entirely, and a run killed mid-training restarts
from its per-epoch resume state (`checkpoints_struct_sparse/<name>_resume.pt`)
— weights, optimizer, scheduler, counters and the torch/numpy/CUDA RNG states,
so the resumed trajectory is the one the uninterrupted run would have had. A
finished run deletes its own resume state. `--stop_after_epochs N` stops a run
cleanly after N epochs if you would rather not kill it.

**Parallelism.** `--gpus "0 1 3"` spreads each stage's pending runs over those
physical GPUs, one run per GPU at a time, and waits for the stage to finish
before starting the next (B3's config depends on the B1/B2 tuning winners). The
distance-mask cache is built once, up front, in a single process — concurrent
workers would otherwise race to write the same memmap.

CPU unit tests (no GPU, tiny tensors):

```bash
python scripts/struct_sparse/test_torch_compat.py   # torch 1.13 compat + baseline equality
python scripts/struct_sparse/test_sparse_attn.py    # entmax + gate maths
python scripts/struct_sparse/test_train_smoke.py    # trainer wiring, synthetic data
python scripts/struct_sparse/test_pipeline.py       # run.sh stages + report
```

They write every temporary file under `external/tmp`, never `/tmp`, and they
hide the dataset loader's debug banners (`STRUCT_SPARSE_VERBOSE=1` shows them).
To run them under a specific interpreter, point `STRUCT_SPARSE_PYTHON` at it —
`run.sh` uses it too.

One run on its own:

```bash
python scripts/struct_sparse/train_struct_sparse.py \
    --variant B3 --seed 0 --eval_test \
    --attn_activation entmax --entmax_alpha_mode learnable \
    --attn_ib on --ib_beta 1.0 --ib_r_final 0.7 \
    --out results/struct_sparse/final/B3_s0.json
```

Every entry point is invoked by **file path**, not `python -m`. Both work, but
the path form is immune to an installed distribution that ships its own
top-level `scripts` package: such a package shadows this directory, because a
regular package on `sys.path` beats a namespace directory whatever the order,
and `python -m scripts.struct_sparse.<name>` then fails with
`No module named 'scripts.struct_sparse'`. `scripts/__init__.py` and a small
`sys.path` bootstrap in each entry point close that hole; `run.sh` additionally
checks the import before it starts anything.

## Flags (defaults reproduce PART A exactly)

| flag | default | meaning |
|---|---|---|
| `--attn_activation` | `softmax` | `entmax` switches to α-entmax |
| `--entmax_alpha_mode` | `fixed` | `learnable`: α = 1 + sigmoid(a), one per head per layer, range (1, 2) |
| `--entmax_alpha` | `1.5` | target α when fixed; the init when learnable |
| `--entmax_warmup_frac` | `0.2` | α anneals 1.0 → target over this fraction of training, so nothing is zeroed before the model has learned |
| `--entmax_n_iter` | `15` | bisection steps (15 recovers the exact support; max error 3e-5 vs an 80-step reference) |
| `--attn_ib` | `off` | `on` enables the stochastic gate + IB penalty |
| `--ib_temp` | `1.0` | binary-concrete temperature |
| `--ib_beta` | `1.0` | weight of the KL penalty in the loss |
| `--ib_r` / `--ib_r_final` | `0.9` / `0.7` | prior keep-rate, annealed over the first half of training |

## What is where

| file | role |
|---|---|
| `entmax.py` | α-entmax by bisection, in plain torch, with the closed-form backward (gradients w.r.t. the logits and α). No new dependency. |
| `sparse_attn.py` | `SparseAttnConfig` (the flags), `SparseAttn` (per-module α, the IB gate, the warmup schedules, eval diagnostics), and the model-level helpers the trainer uses. |
| `train_struct_sparse.py` | One run: #103's config, any variant, one seed. Writes a result JSON and a best-validation checkpoint. |
| `extra_edges.py` | Test-time perturbation: extra random edges, hop masks recomputed. |
| `select_best.py` | Picks a tuning winner by validation MAE and prints it as CLI flags. |
| `report.py` | `REPORT.md` + `results.csv`. |
| `run.sh` | The whole experiment from one nohup call: PART A first, pushed, then PART B, the robustness check and the report. Resumable, multi-GPU via `--gpus`. |
| `scratch.py` | `scratch_dir()` — temporary directories under `external/tmp`, and `TMPDIR` pointed there on import. |
| `quiet.py` | Drops the dataset loader's debug banners from a test's stdout. |
| `test_*.py` | CPU tests (see above). |

Plus `../../torch_compat.py` (one level up, beside `data.py`): `any_dims` /
`all_dims` / `version_banner`.

The model file `model_hop_masked_transformer.py` gained one optional argument,
`sparse_attn_cfg`, threaded model → layer → `HopMaskedMHA`. With it unset (or
set to the default config) the module creates no extra parameters and the
forward pass is **bit-identical** to the pre-change file, in train and eval mode
— `test_sparse_attn.py` checks this, and it was verified against the pre-change
file directly.

## Version compatibility

The VM runs **torch 1.13.1, python 3.10.12, CUDA 11.7**; local development runs
torch 2.x, which accepts things 1.13 does not. Two incompatibilities were found
and fixed:

| where | problem | fix |
|---|---|---|
| `model_hop_masked_transformer._build_per_head_mask` | `(...).any(dim=(-2, -1))` — torch 1.13 takes only a single int `dim`, so this raised `TypeError: any() received an invalid combination of arguments` and **blocked PART A as well as PART B** | `torch_compat.any_dims(x, (-2, -1))`, which reduces one dim at a time |
| `train_struct_sparse._load_resume` | `torch.load(..., weights_only=False)` — the keyword does not exist in 1.13 | `_torch_load()`, which passes it and falls back on `TypeError`; this also survives torch 2.6, where the default flipped to `True` |

**The tuple-dim line was not written by this branch.** It arrived with commit
`32c09a9` (*bugfixes and experiment configs*, 2026-07-07), well before the
branch point at `e1f01e8`, and `git diff e1f01e8...struct-sparse-attn` does not
touch `_build_per_head_mask`. The same line is fixed the same way on branch
`path_experiments` (commit `cf8903a`), which was never merged into the line of
work this branch forked from. It is a pre-existing incompatibility, fixed here
because it blocks the baseline.

Since `_build_per_head_mask` is core code shared with PART A,
`test_torch_compat.py` proves the change is inert: the old tuple-dim body
(copied verbatim into the test) and the new one give identical masks on random
graphs, and a full default-flag forward pass — weights, eval mode and train mode
with the same RNG draw — is **bitwise identical** to the model file at
`e1f01e8`. It also scans the branch's own code for torch-2.x-only APIs
(`torch.compile`, `scaled_dot_product_attention`, `torch.func`, tuple dims,
`set_default_device`, …) and fails if one appears.

`run.sh` and every training process record `python / torch / cuda / gpu` in
`progress.txt` at startup, so a silent interpreter change is visible in the log.

A local environment matching the VM is worth keeping for the tests:

```bash
# from the repo root; external/ is git-ignored
uv venv external/venv-vm310 --python 3.10
uv pip install --python external/venv-vm310/Scripts/python.exe \
    --index-url https://download.pytorch.org/whl/cpu torch==1.13.1+cpu
uv pip install --python external/venv-vm310/Scripts/python.exe \
    numpy==1.24.4 scipy==1.10.1 torch_geometric==2.3.1
```

## Design notes

**entmax.** `entmax_α(z) = [(α−1)z − τ]₊^(1/(α−1))`, τ found by bisection
(Peters et al. 2019; Correia et al. 2019). Masked positions arrive as `-inf`;
they are replaced by a finite sentinel that is guaranteed to fall below τ, so
they receive **exactly** 0 and no `inf − inf` reaches the loop. A query row with
no permitted key returns all zeros, matching the baseline's
`softmax → nan_to_num(0)`. α ≤ 1.01 takes the softmax branch, which is the
α → 1 limit, so the warmup starts from exactly the baseline. Hop 0 is in every
head's hop set, so each real row always keeps its own entry.

**IB gate.** `p_ij = sigmoid(s_h · logit_ij + b_h)`, with `s_h` init 0 and `b_h`
init `logit(0.9)` — at step 0 the gate keeps ~everything and the penalty is ~0.
Training samples a binary-concrete mask and adds `log(m + 1e-6)` to the logits;
evaluation adds `log p`. The diagonal is never gated. The penalty is
`KL(Bern(p) ‖ Bern(r))` averaged over permitted off-diagonal pairs, averaged
again over layers (so β means the same thing at any depth) and added to the loss
as `β · KL`.

**Cost.** The bisection is the dominant elementwise work: ~15 passes over the
`(B, H, N, N)` score tensor per layer. On CPU the normalization step alone
measures ~11× softmax at `n_iter=15`; on GPU the matmuls absorb much of that,
but expect B1/B3 epochs to run slower than A and B2.
