# Path embeddings and MERW in `hop_masked_light`, and what the PATTERN runs used

Read-only investigation: no training and no code changes. File:line references are
to branch `pattern-eval` (4b5bb6e), unless a commit is named. "The model" is
`model_hop_masked_light.py`; "the training script" is `train_hop_masked_light.py`.

The VM results come from `scripts/inspect_pattern_runs.sh ~`, run on 2026-12-24 (section 5).
All earlier runs live in `~/graphormer_eval/graphormer_ensemble/new_experiments/graph_exp_new`.

## Answers first

1. **Exactly one PATTERN run used path embeddings: `log_pattern_vanilla_pemb.log`.**
   - Configuration: path embeddings on, no MERW, K=8, contiguous.
   - It finished on 2026-10-20 at 21:59, so it ran on the path-embedding code from
     **before the `6e95f62` correction**.
   - Its learned path gates are far from 0 (+0.349, +0.365, −0.373, −0.374), so the
     path embeddings really were used.
   - Its test plain accuracy, **0.9100**, is the highest of all PATTERN runs
     (EXP 3: 0.9020). Its weighted accuracy has not been measured.
   - Every other run had path embeddings off: EXP 3, EXP 4, and the two gate runs
     built on EXP 3.
   - The two K=3 gate experiments used a different model file,
     `model_hop_masked_transformer.py`, which has neither path embeddings nor MERW.
2. **MERW and path embeddings are separate mechanisms.**
   - Path embeddings always follow **shortest paths**, using Floyd–Warshall
     predecessors.
   - MERW never chooses or changes those paths. Its walks are used in exactly one
     place: a module that enriches the **node features** before the first
     transformer layer.
3. **Key question: with `use_merw=True` and path embeddings off, does MERW change
   the computation? Yes, but only through a learned scalar gate that starts at 0.**
   - The module's output is `dense_x + path_gate · LayerNorm(x_path)`, with
     `path_gate = 0` at init (`model_hop_masked_light.py:1179`, `:1286`).
   - At init the output is therefore bitwise identical with or without the walks.
     Training moves the gate: at step 0 it is the only MERW parameter with a
     gradient. Once it is nonzero, the output depends on the walks.
   - The code path is the same in `9a663b3`, the code EXP 3 and EXP 4 were trained
     with. I checked all of this on CPU (section 2).
   - **It did reach EXP 3 and EXP 4.** Their checkpoints learned MERW gates of
     **−0.796 (EXP 3)** and **+0.365 (EXP 4)**. The two retrained EXP 3 gate runs
     learned −0.730 and −0.710.
     - The gate multiplies a LayerNorm-ed vector, so a gate around 0.4–0.8 adds a
       term on the scale of the node features. The sign does not matter: the
       LayerNorm's own weights can flip the direction.
     - Reaching the model is not the same as helping. The path-embedding run without
       MERW scored higher (0.9100), and no PATTERN run has MERW and path embeddings
       both off, so MERW's own gain has not been measured.
4. **The "corrected path embeddings" commit is `6e95f62`** (2026-10-25,
   sajan-gohil, "added edge pos correction").
   - Before it, a path's embedding was a sum of linear per-edge terms, with position
     embeddings added separately. A sum like that comes out the same whatever order
     the edges are in, so the embedding could not tell paths apart by edge order.
   - The fix passes each edge through a small MLP of
     `[x_u ; e_uv ; x_v ; pos_r]` before the sum, which ties each edge's content to
     its position on the path.
   - EXP 3 and EXP 4 ran on your line of commits before that fix arrived (it came in
     with the merge `418556e`, 2026-11-30). This does not matter for them, because
     they had path embeddings off.
   - **It does matter for `vanilla_pemb`.** That run used the old, order-blind version.
     On PATTERN this probably matters little: nearly every pair is at distance 1 or 2,
     and a 2-edge path s→p→t is still told apart by its middle node p. The old version
     only loses track of which edge came first.

## 1. Path embeddings

### Where they live

| piece | where |
|---|---|
| flag and its sub-options | training script: `--use_path_embeddings`, `--path_node_terms`, `--path_ties`, `--path_pool`, `--path_attn_heads`, `--path_rebuild`, `--path_norm`, `--one_linear(_path)` (lines 147–190) |
| shortest-path predecessors | `data.py:507` `_compute_pred_matrix_single` (scipy `floyd_warshall(..., return_predecessors=True)`, `:517`), cached as `dist_cache/{split}_pred.dat` by `precompute_predecessors` (`:521`, called only if `use_path_embeddings`, `:1305`) |
| per-batch index lists | `data.py:768` `_path_levels`; the collate puts `pred` and `levels` in `batch.path_data` |
| the module | `model_hop_masked_light.py:373` `class PathEmbedder` (built at `:1485`) |
| use in attention | `HopMaskedMHA.forward`: logits `:764`, outputs `:788`; per-layer gate `path_gate_scale` (`:726`, zero-initialised) |
| when it runs | model `forward`, `:1878` `if self.use_path_embeddings:` → `build_path(0, dense_x)` (`:1897`) |

### What is computed, step by step

For every pair of nodes (s, t) in a graph:

1. **Find one shortest path s → t.**
   - `pred[s, t]` is the node just before t on a shortest path from s, from
     Floyd–Warshall. Walking back from t gives the whole path.
   - `--path_ties uniform` instead averages over *all* shortest paths, using path
     counts.
   - The paths are shortest paths by hop count. They are not MERW walks.
2. **Make one term per edge on the path.** For the edge u→v at position r (1 = first
   edge after s), the term is
   `T = MLP([x_u ; BondEnc(e_uv) ; x_v ; pos_emb[r−1]])`.
   - x is the node state (the encoder output, after MERW if MERW is on).
   - e is the edge feature. **PATTERN has none, so this input is 0.**
   - pos_emb is a learned embedding of the step position.
   - The MLP's first layer is split into blocks: `W_s x_u + W1_e e + W_t x_v + W1_p pos`,
     then GELU, then `edge_pos_out`.
   - `--path_node_terms` drops some of those inputs. `--one_linear_path` drops the
     output layer.
3. **Sum the terms along the path.** The sum is computed level by level, as
   `S(s,t) = S(s,p) + T(p→t)` with p = pred[s,t]. It is then scaled by 1/√k, where
   k = d(s,t).
4. **Add a distance embedding.** `hop_emb[d(s,t)]` is added. Its row K is shared by
   all pairs at distance ≥ K and by unreachable pairs.
5. **Normalise and mask.** A LayerNorm is applied (where depends on `--path_norm`),
   and padding pairs are set to 0.
   - Result: **P, shape (B, N, N, d)**, built once per forward and shared by all
     layers and heads. With `--path_rebuild` it is rebuilt before every layer.
   - With `--path_pool attn`, a softmax-weighted sum over the path's edges is also
     added, with the start node s as the query. It enters through a zero-initialised
     `att_mix`.

### How P enters attention

P is viewed as (B, N, N, H, Dh), so head h uses its own Dh slice of each pair's
vector. In every layer, with a learned scalar g = `path_gate_scale` that starts at 0:

- **logits:** `score_ij += g · (q_i · P_ij) / √Dh`. This acts like an extra key for
  pair (i, j) (`:764`).
- **outputs:** `out_i += g · Σ_j attn_ij · P_ij`. This acts like an extra value
  (`:788`).

Because g starts at 0, a model with path embeddings computes exactly the same thing
as one without, until g moves. The name contains "scale", so g has no weight decay
(`optim_utils.py:11`).

### Cost and limits

- **Memory.** P is a dense float32 (B, N, N, d) tensor. On PATTERN (batch 32, up to
  ~190 nodes, d = 64) it is about 0.25–0.3 GB per copy. Backward keeps it plus the
  per-level sums, so expect a few times that.
- **Time.** Each layer adds two einsums of order B·N²·d. The collate also builds the
  predecessor and level index lists on the CPU for every batch.
- **Disk.** The predecessor cache is one N×N int16 matrix per graph, about 0.4 GB for
  PATTERN.
- **Maximum path length** is L = min(K−1, max_hops).
  - Pairs farther apart than K−1 hops get only `hop_emb[K]`, with no path sum.
  - Only K−1 position embeddings are used (`pos_emb` has max_hops rows).
  - On PATTERN almost every pair is within distance 2, so K = 3 covers all paths
    except those of the 3 graphs that have distance-3 pairs.

## 2. MERW (maximal entropy random walk)

### Where it lives

| piece | where |
|---|---|
| flags | training script: `--use_merw`, `--merw_feature_type node\|edge\|both`, `--merw_num_paths` (20), `--merw_path_len` (3), `--merw_merge concat\|conv\|cross_attn` |
| walk sampling | `data.py:567` `_compute_merw_single`; cached as `dist_cache/{split}_merw_p{P}_l{L}.dat` by `precompute_merw_paths` (`:669`), called only if `use_merw` (`:1315`) |
| batching | collate appends `(merw_paths, merw_dists)`, each (B, N, M, L+1) (`data.py:954`) |
| passed to the model | training script `run_epoch`: `model(..., merw_paths=..., merw_dists=...)` (`:396–399`) |
| the module | `model_hop_masked_light.py:1100` `class MERWPathEncoder`, built at `:1494` |
| where its output goes | model `forward`, `:1835–1838`: `dense_x = self.merw_path_encoder(dense_x, merw_paths, ...)`, before the first layer (`:1839` embedding dropout, then the layers) |

### What it computes

1. **Transition matrix, once per graph.**
   - ψ is the leading eigenvector of the adjacency matrix A, with eigenvalue λ
     (`eigsh`).
   - `P_ij = A_ij ψ_j / (λ ψ_i)`, then rows are normalised (`data.py:603`).
   - This is the maximal-entropy random walk. Unlike the ordinary walk D⁻¹A, it
     prefers steps toward nodes with large ψ, which sit in well-connected parts of
     the graph.
2. **Walks.**
   - From every node, 20 walks of 3 steps are sampled. Each walk is stored with each
     visited node's shortest-path distance from the start (`merw_dists`).
   - Sampling uses numpy's global random state inside worker processes
     (`Pool.imap`, `data.py:720`), so it is not reproducible: a re-sampled cache
     gives different walks.
3. **Encoding, in `MERWPathEncoder`.** Each walk becomes a sequence of tokens:
   - **node** mode: the node states of the visited nodes, plus step and distance
     embeddings.
   - **edge** mode: the edge embeddings along the walk, plus step and distance.
     **PATTERN has no edge features**, so the edge input is a vector of ones and
     every edge token is the same. An "edge" walk on PATTERN therefore carries only
     the steps and the distances of the visited nodes from the start (EXP 4).
   - **both**: the edge and node tokens added together.

   Then:
   - The tokens are merged into one vector per walk (`concat` uses an MLP).
   - The node attends over its 20 walk vectors (query: its own state).
   - The result is added to its state through the gate:
     **`dense_x + path_gate · LayerNorm(x_path)`, with `path_gate` starting at 0.0**.
     The gate has weight decay, because its name has no "scale"/"norm"/"bias".

**What MERW does not do:**
- It does not choose paths for the path embeddings, which use Floyd–Warshall
  predecessors.
- It adds no attention bias.
- It does not change the hop masks.

### The key question, traced and checked

With `use_merw=True` and `use_path_embeddings=False`:

- **The data:** the loader samples or loads the walks and the collate returns 5 items
  (`data.py:1315`, `:954`).
- **The training script** passes them to the model (`:398`).
- **The model** applies `MERWPathEncoder` to the node states (`:1835`). Nothing else
  in the model uses them.
- **The gate** makes it a no-op at init.
- **EXP 3's code is the same.** At `9a663b3` the same three steps exist (training
  script `:257`, model `:1505`, gate init `:976`, gate use `:1083`). There has been
  no change to `MERWPathEncoder` since.

CPU check: torch 1.13.1, the tiny fake PATTERN dataset of the test suites,
`hidden_dim 16`, K = 3, real loader and collate. The script was not committed.

| check | node mode | edge mode |
|---|---|---|
| batch items | 5 (walks included) | 5 |
| `path_gate` at init | 0.0 | 0.0 |
| gate 0: walks given vs withheld, outputs bitwise equal | **True** | **True** |
| gate set to 0.5: bitwise equal | False (max diff 0.35) | False (0.41) |
| gate 0.5, each node given another node's walks: max diff | 0.038 | 0.235 |
| first training step: gradient on `path_gate` | 0.0070 | 0.2218 |
| first training step: other MERW parameters with a nonzero gradient | 0 of 16 | 0 of 18 |

Building the model twice with the same seed (`use_merw` True vs False) gives
different outputs. That is because of initialisation, not MERW: the MERW module draws
random numbers before the transformer layers, so the shared weights differ. After
copying the shared weights into the model without MERW, the two outputs are
**bitwise equal** while the gate is 0.

On the tiny fake dataset, one real training epoch moved the gate from 0 to +0.003
(the test run in section 5). In a 100-epoch run it is expected to move further, but
only EXP 3's checkpoint can say how far.

## 3. History

### Path embeddings

All of these commits are by sajan-gohil.

| commit | date | message | what changed |
|---|---|---|---|
| `6ed649d` | 2026-10-01 | added light with edge emb | first path embeddings in the light model; explicit shortest-path edge lists cached per graph (`PathEdgeStore`) |
| `56e95ae` | 2026-10-05 | fixed model bugs | the edge lists are replaced by a Floyd–Warshall predecessor matrix per graph (any path is rebuilt from it) |
| `7431735` | 2026-10-17 | updates in light | LayerNorm on P; the zero-initialised per-layer gate `path_gate_scale`, added to logits and outputs; diagnostics |
| `47c00b4` | 2026-10-20 | model updates | `_path_levels`: per-level index lists from the collate, so the recursion runs without GPU→CPU syncs |
| `097d08b` | 2026-10-21 | added optimizations | speed only (hop tags cached, metrics kept on the device) |
| **`6e95f62`** | **2026-10-25** | **added edge pos correction and new synthetic tests** | **the correction.** Before: per edge, `W_s x_u + W_t x_v + W_e e`, with the cumulative sum of `pos_emb` added after the sum, so the result did not depend on the order of the edges. After: `MLP([x_u ; e ; x_v ; pos_r])` per edge, then the sum, so content is tied to position. Also adds `run_synthetic_binding_tests.sh` |
| `934f3e6` | 2026-11-02 | updated scripts | `--path_node_terms` (choose which MLP inputs are used) |
| `486dc5d` | 2026-11-11 | added linear head | `--one_linear` (single-layer path MLP) |
| `9f4b5ae` | 2026-11-12 | added improvements | `--path_norm sum\|term\|none` (where the LayerNorm sits) |
| `aeed2c9`, `d9b0030`, `d7b909f`, `1721705` | 2026-11-17/18 | updates / updated data / added mrr flags | `--path_ties uniform`: average over all shortest paths (tie triples from the collate); float32 path sum under autocast |
| `0993655` | 2026-11-22 | hyperparam_tuning_scripts | `--path_pool attn` (query-weighted pooling over a path's edges), `--path_rebuild` |

### MERW

All of these commits are by NyshG13.

| commit | date | message | what changed |
|---|---|---|---|
| `2ca1c1d` | 2026-09-26 | Add MERW path sampling and sequence-distance path aggregation | first MERW, in another model (not an ancestor of the light model's MERW) |
| `9a663b3` | 2026-10-20 | integrate MERW node and edge path enrichment into hop_masked_light | `MERWPathEncoder`, MERW sampling in `data.py`, the flags. Unchanged in the model since then |
| `7e0e614` | 2026-10-28 | EXP 4/5/6 for Cora | only new arguments passed through `get_loaders` |

**Two lines of history.**
- Your commits (`9a663b3` → `f529902` → `9f94fd5` → …) did not contain the mentor's
  commits from `097d08b` on, including `6e95f62`. The two lines were joined by the
  merge `418556e` on 2026-11-30.
- I checked this with `git merge-base --is-ancestor`: `6e95f62` is not an ancestor of
  `9a663b3`, `f529902`, `9f94fd5`, `7e0e614` or `c9ac1ea`.

## 4. Which PATTERN runs used what

Dates and code versions are as recorded. EXP 3's and EXP 4's training code is dated by
its argument list:
- It contains `use_merw` (added in `9a663b3`, 2026-10-20) but not `no_random_global`
  (added in `9f94fd5`, 2026-10-27).
- So it is your line between those two commits. The checkpoints also reproduce their
  logs exactly with the `9a663b3` model code (results/pattern_eval).

`vanilla_pemb` is dated the same way: it has `use_path_embeddings` but no `use_merw`,
and its log was finished at 21:59 on 2026-10-20.
- So its code is the mentor's path-embedding code as of `7431735` (2026-10-17) or
  `47c00b4` (2026-10-20 13:40).
- Both of those have the old linear per-edge terms, the LayerNorm, and the
  zero-initialised path gates. Neither has the `6e95f62` correction.
- An `'amp'` key in the log's first line would mean `47c00b4`.

"Log written" is the time the log file was last modified, i.e. when the run ended.

| run | date | code | use_path_embeddings | use_merw | merw mode | K | hop_mode | path fix `6e95f62` included? | MERW code `9a663b3` included? | test plain | test weighted |
|---|---|---|---|---|---|---|---|---|---|---|---|
| EXP 3, job 1442282, `log_pattern_merw_node.log` (VM) | log written 2026-10-21 00:42 | `9a663b3` (your line) | False | True | node | 8 | contiguous | no (irrelevant: path embeddings off) | yes | 0.9020 | 0.7919 |
| EXP 4, job 1591899, `log_pattern_merw_edge.log` (VM) | log written 2026-10-21 12:56 | `9a663b3` (your line) | False | True | edge (constant edge input on PATTERN) | 8 | contiguous | no (irrelevant) | yes | 0.9015 | 0.7746 |
| **`log_pattern_vanilla_pemb.log`** (VM) | log written 2026-10-20 21:59, best epoch 27 | mentor's path code, `7431735` / `47c00b4` era (before `9a663b3`) | **True** (gates +0.349 / +0.365 / −0.373 / −0.374) | – (no flag) | – | 8 | contiguous | **no**: the run ended 5 days before the fix | no | **0.9100** (val 0.9094) | not measured |
| pattern_gate K=3, A s0 / s1 (softmax) | results 2026-12-20 (`fba28ac`) | `model_hop_masked_transformer.py` (has no path-embedding or MERW code) | – | – | – | 3 | contiguous | n/a | n/a | not recorded | 0.508 / 0.516 |
| pattern_gate K=3, B2 s0 / s1 (IB gate) | 2026-12-20 | same | – | – | – | 3 | contiguous | n/a | n/a | not recorded | 0.520 / 0.500 |
| pattern_gate_merw, B2 s0 / s1 (EXP 3 + IB gate, retrained) | results 2026-12-21 (`e6ff54e`) | model `9a663b3` (`git show`), driver on `pattern-gate-merw` | False | True (gates −0.730 / −0.710) | node | 8 | contiguous | no (irrelevant) | yes | 0.8962 / 0.9025 | 0.7741 / 0.8011 |
| pattern_eval (evaluation of EXP 3 / EXP 4, no training) | 2026-12-22…24 | `9a663b3` model code | – | – | – | – | – | – | – | as EXP 3 / EXP 4 | as EXP 3 / EXP 4 |

The MERW gates are those learned in each run's checkpoint: EXP 3 **−0.796**,
EXP 4 **+0.365**.

**Conclusions:**
- **Exactly one PATTERN run used path embeddings: `vanilla_pemb`.**
  - It used the pre-correction version, with no MERW.
  - It has the best plain test accuracy so far (0.9100, against 0.9020 for EXP 3).
  - Its path gates moved well away from 0, so the path embeddings were in use.
- **"MERW node features" in EXP 3 reached the model.** Its learned gate is −0.796, on
  a LayerNorm-ed term, so the walks contribute on the scale of the node features.
  EXP 4's edge-mode walks reached it too (gate +0.365), although on PATTERN they
  carry only walk structure, because the edge input is constant.
- **Whether MERW helps is not established.**
  - The only run without MERW also had path embeddings, so it differs from EXP 3 in
    two ways at once.
  - Its higher plain accuracy (+0.8 points) does not separate the two.
  - The clean comparison would be EXP 3 with `--use_merw` off and nothing else
    changed.
  - The weighted accuracy of `vanilla_pemb` is also still unknown. It can be measured
    from its checkpoint, the same way pattern_eval measured EXP 3 and EXP 4.
- The rows without a log in the scan (the `checkpoints_pattern_gate_k3*` and
  `checkpoints_pattern_gate_merw` files) are this repository's gate experiments. Their
  checkpoints store a `config` instead of `args`, so the script shows "?". Their
  configuration is in the table above, from their result files.

## 5. Logs that live only on the VM

`scripts/inspect_pattern_runs.sh` (with `scripts/inspect_pattern_runs.py`) is
read-only and never uses /tmp (TMPDIR is set to `$REPO/external/tmp`).

1. It walks `$HOME`, or the folders you give it, and finds every `*.log` / `*.out`
   whose first lines hold a training-script argument dict with dataset PATTERN.
2. It prints one table row per run:
   - the log's date and the run folder's current git HEAD;
   - the configuration (path embeddings, MERW, mode, K, hop_mode);
   - the code version, dated from its argument list, and whether the code includes
     `6e95f62`;
   - whether the log loaded MERW walks and shortest-path predecessors;
   - the BEST line;
   - from the checkpoint in the run's `save_dir`, the **learned `merw_path_encoder.path_gate`
     and per-layer `path_gate_scale`**, and whether a `PathEmbedder` is present.
3. Checkpoints under a folder named `*pattern*` without a matching log, such as
   `vanilla_pemb`, get a row built from the `args` stored in the checkpoint.

```bash
cd ~/graphormer_eval && git fetch origin && git checkout doc-path-emb && git pull
cd new_experiments/graph_exp_new && conda activate s2gnn
bash scripts/inspect_pattern_runs.sh ~ | tee logs/inspect_pattern_runs.md
```

Run it from this clone, which has the script. Searching `~` covers the earlier runs in
`~/graphormer_eval/graphormer_ensemble/new_experiments/graph_exp_new`, which does not
have the script. To scan only that folder, pass it as the root:
`bash scripts/inspect_pattern_runs.sh ~/graphormer_eval/graphormer_ensemble`.

Tested locally on a 1-epoch run with MERW and path embeddings both on. It found the
log, read the configuration, dated the code to after `0993655`, and read the gates
from the checkpoint: MERW gate +0.003, path gates +0.003 / −0.000.
