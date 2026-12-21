# PCQM-Contact evaluation

Run from the repository root with the original PyG data and caches.

```bash
python train_hop_v2.py --device cuda:2 --audit_pcqm checkpoints_hop_masked_pcqm_v2_legacy_global_seed0_dotpath/best_PCQM-Contact.pt
```

The audit restores model settings from the checkpoint, uses evaluation mode and prints one PCQM_AUDIT JSON record per split. Use `--audit_split val` during development. Compare raw against the saved score for raw-selected runs. Historical filtered scores used different weighting and tie rules.

## Evaluation references

- [LRGB, §3.3](https://arxiv.org/abs/2206.08164) describes filtered ranking. The released [LRGB](https://github.com/vijaydwivedi75/lrgb/blob/main/graphgps/head/inductive_edge.py), [GraphGPS](https://github.com/rampasek/GraphGPS/blob/main/graphgps/head/inductive_edge.py) and [Exphormer](https://github.com/hamed1375/Exphormer/blob/main/graphgps/head/inductive_edge.py) heads use raw ranking. Each positive competes with every other tail in its molecule, including self and other contacts.
- [Tönshoff et al., Figure 3 and Table 6](https://arxiv.org/abs/2309.00367) and [their evaluator](https://github.com/toenshoff/LRGB/blob/main/graphgps/head/inductive_edge.py#L62-L142) define all three variants. Filtered masks other contacts. Extended filtered also masks self. We preserve the positive-first argsort, masked slots and averaging over positives within each molecule, then over molecules. For dot_path the scoring matrix includes the learned symmetric path correction.
- Additional diagnostics use the same candidate sets. Each _neutral value averages reciprocal ranks over all possible positions within an exact tie. Each _tie_rate is the graph-averaged fraction of positives tied with any competitor. These diagnostics are separate from published scores.

## Data and training

[GraphGPS](https://github.com/rampasek/GraphGPS/blob/main/configs/GPS/pcqm-contact-GPS.yaml), [Exphormer](https://github.com/hamed1375/Exphormer/blob/main/configs/Exphormer_LRGB/PCQM_Contact.yaml) and [Tönshoff](https://github.com/toenshoff/LRGB/blob/main/configs/LRGB-tuned/pcqm-contact-GPS.yaml) select the shuffle split with negative resampling. This script keeps the packaged [PyG LRGB splits](https://github.com/pyg-team/pytorch_geometric/blob/master/torch_geometric/datasets/lrgb.py). Exact molecule identity against the original raw split files was not independently verified.

For new reference-style training use `--link_negatives reference`. The [structured sampler](https://github.com/rampasek/GraphGPS/blob/main/graphgps/loader/dataset/pcqm4mv2_contact.py) draws two tails per positive, allows self, retries positive collisions and duplicates up to ten times and discards unresolved draws. RNG order can differ from GraphGym. The original run used legacy sampling with one draw. Validation/test BCE uses supplied labels when negatives exist. MRR always ranks all candidates, independent of sampled negatives.

Tönshoff reports four seeds. Suggested runs use 0, 1, 2, 3 with distinct save directories following [GraphGym's consecutive repeat loop](https://github.com/toenshoff/LRGB/blob/main/main.py#L98-L104) starting at zero. Exact paper run IDs are unconfirmed.

Run `python -m unittest test_pcqm_metrics` for ranking, tie and sampler checks.

## Decoder ablations

Run from the repository root. The default matches the original seed 0 run with legacy sampling. The second command runs a separate 20-run experiment.

```bash
python run_pcqm_ablations.py --device cuda:2
python run_pcqm_ablations.py --device cuda:2 --sampler reference --seeds 0 1 2 3
```

- dot uses endpoint similarity.
- dot_distance adds a learned scalar for each shortest distance 0 through 9 and one shared overflow/unreachable bucket.
- path_only scores the initial path features directly, bypassing transformer layers and endpoint similarity. It still learns atom and bond features.
- dot_path_no_dist retains the full encoder and omits the explicit distance embedding from the pair readout before normalization. Path length is still implicit in path content and positions.
- dot_path uses the original symmetric path correction.

Use --dry-run to inspect commands, --decoders to select a subset, or --audit-only to reevaluate runner checkpoints. Completed training runs are reused. For interrupted training with an existing checkpoint choose a fresh --output directory to restart. Results are under pcqm_ablations/<sampler>/summary.csv with one row per seed, decoder and split. Run only one writer per output and sampler.
