# Cora LLM v2 — Fair Tuning, Fusion & Ensembles Final Results

Model backbone, hop masks (`cora_4hops_ego_biased_8heads.json`, `K=4`, `d=128`, `H=8`, `L=2`), and splits (`planetoid` 10 seeds, `random_602020` 10 fixed splits) unchanged from v1.

## Table 1: Planetoid Public Split (140 / 500 / 1000, 10 seeds)
| Method | Test Acc | Val Acc | Δ vs v1 | Δ vs tuned bow [95% CI] | wins/10 | p (t-test) | p (Wilcoxon) | Input Dim | Params |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| HopMasked `bow` | 0.8226 ± 0.0063 | 0.8156 ± 0.0052 | +0.0000 | +0.0000 [+0.0000, +0.0000] | 0/10 | 1.0000 | 1.0000 | 1433 | 449671 |
| HopMasked `ta_e5` | 0.8253 ± 0.0079 | 0.8314 ± 0.0035 | -0.0011 | +0.0027 [-0.0058, +0.0112] | 5/10 | 0.4902 | 0.6250 | 1024 | 397319 |
| HopMasked `e_e5` | 0.8160 ± 0.0111 | 0.8294 ± 0.0100 | -0.0004 | -0.0066 [-0.0165, +0.0033] | 4/10 | 0.1652 | 0.2604 | 1024 | 397319 |
| HopMasked `ta_e_e5__concat` | 0.8358 ± 0.0041 | 0.8460 ± 0.0046 | +0.0037 | +0.0132 [+0.0074, +0.0190] | 9/10 | 0.0006 | 0.0076 | 2048 | 528391 |
| HopMasked `ta_e_e5__mean` | 0.8328 ± 0.0082 | 0.8440 ± 0.0030 | +0.0007 | +0.0102 [+0.0012, +0.0192] | 8/10 | 0.0312 | 0.0853 | 1024 | 397319 |
| HopMasked `ta_e_e5__proj_concat` | 0.8319 ± 0.0049 | 0.8380 ± 0.0067 | -0.0002 | +0.0093 [+0.0033, +0.0153] | 9/10 | 0.0066 | 0.0195 | 2048 | 397319 |
| HopMasked `kea_e5__mean` | 0.8286 ± 0.0085 | 0.8306 ± 0.0043 | +0.0086 | +0.0060 [-0.0014, +0.0134] | 7/10 | 0.1009 | 0.1309 | 1024 | 397319 |
| HopMasked `kea_e5__proj_concat` | 0.8255 ± 0.0125 | 0.8196 ± 0.0077 | +0.0055 | +0.0029 [-0.0068, +0.0126] | 6/10 | 0.5171 | 0.6250 | 2048 | 397319 |
| GCN `bow` | 0.8231 ± 0.0072 | 0.8092 ± 0.0035 | +0.0021 | +0.0005 [-0.0074, +0.0084] | 5/10 | 0.8893 | 0.9219 | 1433 | 184455 |
| GCN `ta_e5` | 0.8238 ± 0.0087 | 0.8268 ± 0.0043 | -0.0094 | +0.0012 [-0.0081, +0.0105] | 6/10 | 0.7777 | 0.7695 | 1024 | 66055 |
| GCN `ta_e_e5__concat` | 0.8385 ± 0.0061 | 0.8406 ± 0.0047 | -0.0003 | +0.0159 [+0.0094, +0.0224] | 9/10 | 0.0004 | 0.0039 | 2048 | 526343 |
| ens {bow,ta_e5,e_e5} (simplex [0.2, 0.3, 0.5]; bow+ta_e5+e_e5) | 0.8309 ± 0.0042 | 0.8320 ± 0.0083 | +0.0035 | +0.0083 [+0.0023, +0.0143] | 8/10 | 0.0119 | 0.0195 | ensemble | ensemble |
| ens {bow,ta_e5,e_e5} (equal; bow+ta_e5+e_e5) | 0.8338 ± 0.0042 | 0.8294 ± 0.0050 | +0.0064 | +0.0112 [+0.0064, +0.0160] | 10/10 | 0.0005 | 0.0020 | ensemble | ensemble |
| ens {bow,ta_e_e5} (simplex [0.0, 1.0]; bow+ta_e_e5__concat) | 0.8358 ± 0.0041 | 0.8460 ± 0.0046 | +0.0084 | +0.0132 [+0.0074, +0.0190] | 9/10 | 0.0006 | 0.0039 | ensemble | ensemble |
| ens {bow,ta_e_e5} (equal; bow+ta_e_e5__concat) | 0.8386 ± 0.0045 | 0.8278 ± 0.0086 | +0.0112 | +0.0160 [+0.0121, +0.0199] | 10/10 | 0.0000 | 0.0020 | ensemble | ensemble |
| ens {ta_e5,e_e5} (simplex [0.9, 0.1]; ta_e5+e_e5) | 0.8270 ± 0.0084 | 0.8314 ± 0.0051 | -0.0004 | +0.0044 [-0.0040, +0.0128] | 6/10 | 0.2684 | 0.3750 | ensemble | ensemble |
| ens {ta_e5,e_e5} (equal; ta_e5+e_e5) | 0.8311 ± 0.0050 | 0.8298 ± 0.0075 | +0.0037 | +0.0085 [+0.0026, +0.0144] | 9/10 | 0.0102 | 0.0137 | ensemble | ensemble |
| ens {bow,best_fused} (simplex [0.0, 1.0]; bow+ta_e_e5__concat) | 0.8358 ± 0.0041 | 0.8460 ± 0.0046 | +0.0084 | +0.0132 [+0.0074, +0.0190] | 9/10 | 0.0006 | 0.0039 | ensemble | ensemble |
| ens {bow,best_fused} (equal; bow+ta_e_e5__concat) | 0.8386 ± 0.0045 | 0.8278 ± 0.0086 | +0.0112 | +0.0160 [+0.0121, +0.0199] | 10/10 | 0.0000 | 0.0020 | ensemble | ensemble |

**Best by validation (planetoid):** HopMasked `ta_e_e5__concat` — val = 0.8460 ± 0.0046, test = 0.8358 ± 0.0041

1. On `planetoid`, **HopMasked `ta_e_e5__concat`** ranks highest by validation accuracy (val `0.8460`, test `0.8358 ± 0.0041`).
2. Among single HopMasked models, `ta_e_e5__concat` changes test accuracy by `+0.0132` vs tuned BoW (`0.8226`, wins `9/10`, paired t p=`0.0006`).
3. Best HopMasked (`ta_e_e5__concat` test `0.8358`) vs best tuned GCN (`ta_e_e5__concat` test `0.8385`): diff `-0.0027`; best simplex ensemble `0.8358`.

### HopMasked vs. Tuned GCN (Same Features, planetoid)
| Feature | Δ (HopMasked − GCN) [95% CI] | W/T/L | p (t-test) | p (Wilcoxon) |
|---|---:|---:|---:|---:|
| `bow` | -0.0005 [-0.0084, +0.0074] | 5/0/5 | 0.8893 | 0.9219 |
| `ta_e5` | +0.0015 [-0.0073, +0.0103] | 6/0/4 | 0.7074 | 0.6953 |
| `ta_e_e5__concat` | -0.0027 [-0.0091, +0.0037] | 3/0/7 | 0.3666 | 0.2324 |

## Table 2: Random 60/20/20 Split (10 fixed splits × paired seed)
| Method | Test Acc | Val Acc | Δ vs v1 | Δ vs tuned bow [95% CI] | wins/10 | p (t-test) | p (Wilcoxon) | Input Dim | Params |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| HopMasked `bow` | 0.8829 ± 0.0131 | 0.8939 ± 0.0137 | +0.0017 | +0.0000 [+0.0000, +0.0000] | 0/10 | 1.0000 | 1.0000 | 1433 | 449671 |
| HopMasked `ta_e5` | 0.8912 ± 0.0120 | 0.9079 ± 0.0135 | +0.0022 | +0.0083 [-0.0028, +0.0194] | 6/10 | 0.1254 | 0.1386 | 1024 | 397319 |
| HopMasked `e_e5` | 0.8770 ± 0.0145 | 0.8915 ± 0.0117 | -0.0022 | -0.0059 [-0.0164, +0.0046] | 3/10 | 0.2368 | 0.1609 | 1024 | 397319 |
| HopMasked `ta_e_e5__concat` | 0.8899 ± 0.0147 | 0.9055 ± 0.0127 | +0.0017 | +0.0070 [-0.0044, +0.0184] | 8/10 | 0.2001 | 0.1934 | 2048 | 528391 |
| HopMasked `ta_e_e5__mean` | 0.8858 ± 0.0130 | 0.9031 ± 0.0130 | -0.0024 | +0.0029 [-0.0067, +0.0126] | 6/10 | 0.5078 | 0.4065 | 1024 | 397319 |
| HopMasked `ta_e_e5__proj_concat` | 0.8875 ± 0.0146 | 0.9046 ± 0.0134 | -0.0007 | +0.0046 [-0.0052, +0.0144] | 7/10 | 0.3167 | 0.2324 | 2048 | 397319 |
| HopMasked `kea_e5__mean` | 0.8832 ± 0.0103 | 0.9017 ± 0.0152 | -0.0053 | +0.0004 [-0.0090, +0.0098] | 5/10 | 0.9314 | 0.8457 | 1024 | 397319 |
| HopMasked `kea_e5__proj_concat` | 0.8923 ± 0.0129 | 0.9044 ± 0.0154 | +0.0037 | +0.0094 [-0.0001, +0.0189] | 7/10 | 0.0519 | 0.0578 | 2048 | 397319 |
| GCN `bow` | 0.8808 ± 0.0106 | 0.8948 ± 0.0171 | -0.0018 | -0.0020 [-0.0098, +0.0058] | 3/10 | 0.5709 | 0.6232 | 1433 | 184455 |
| GCN `ta_e5` | 0.8860 ± 0.0112 | 0.9065 ± 0.0171 | +0.0024 | +0.0031 [-0.0053, +0.0116] | 7/10 | 0.4223 | 0.4316 | 1024 | 264199 |
| GCN `ta_e_e5__concat` | 0.8899 ± 0.0122 | 0.9048 ± 0.0146 | +0.0035 | +0.0070 [+0.0020, +0.0120] | 8/10 | 0.0119 | 0.0208 | 2048 | 131591 |
| ens {bow,ta_e5,e_e5} (simplex [0.0, 1.0, 0.0]; bow+ta_e5+e_e5) | 0.8912 ± 0.0120 | 0.9079 ± 0.0135 | +0.0035 | +0.0083 [-0.0028, +0.0194] | 6/10 | 0.1254 | 0.1934 | ensemble | ensemble |
| ens {bow,ta_e5,e_e5} (equal; bow+ta_e5+e_e5) | 0.8939 ± 0.0132 | 0.9018 ± 0.0132 | +0.0063 | +0.0110 [+0.0049, +0.0172] | 8/10 | 0.0028 | 0.0108 | ensemble | ensemble |
| ens {bow,ta_e_e5} (simplex [0.0, 1.0]; bow+ta_e_e5__concat) | 0.8899 ± 0.0147 | 0.9055 ± 0.0127 | +0.0022 | +0.0070 [-0.0044, +0.0184] | 8/10 | 0.2001 | 0.2324 | ensemble | ensemble |
| ens {bow,ta_e_e5} (equal; bow+ta_e_e5__concat) | 0.8936 ± 0.0130 | 0.9006 ± 0.0141 | +0.0059 | +0.0107 [+0.0024, +0.0190] | 7/10 | 0.0171 | 0.0273 | ensemble | ensemble |
| ens {ta_e5,e_e5} (simplex [1.0, 0.0]; ta_e5+e_e5) | 0.8912 ± 0.0120 | 0.9079 ± 0.0135 | +0.0035 | +0.0083 [-0.0028, +0.0194] | 6/10 | 0.1254 | 0.1934 | ensemble | ensemble |
| ens {ta_e5,e_e5} (equal; ta_e5+e_e5) | 0.8875 ± 0.0117 | 0.8959 ± 0.0116 | -0.0002 | +0.0046 [-0.0033, +0.0125] | 7/10 | 0.2218 | 0.4316 | ensemble | ensemble |
| ens {bow,best_fused} (simplex [0.0, 1.0]; bow+ta_e_e5__concat) | 0.8899 ± 0.0147 | 0.9055 ± 0.0127 | +0.0022 | +0.0070 [-0.0044, +0.0184] | 8/10 | 0.2001 | 0.2324 | ensemble | ensemble |
| ens {bow,best_fused} (equal; bow+ta_e_e5__concat) | 0.8936 ± 0.0130 | 0.9006 ± 0.0141 | +0.0059 | +0.0107 [+0.0024, +0.0190] | 7/10 | 0.0171 | 0.0273 | ensemble | ensemble |

**Best by validation (random_602020):** HopMasked `ta_e5` — val = 0.9079 ± 0.0135, test = 0.8912 ± 0.0120

1. On `random_602020`, **HopMasked `ta_e5`** ranks highest by validation accuracy (val `0.9079`, test `0.8912 ± 0.0120`).
2. Among single HopMasked models, `ta_e5` changes test accuracy by `+0.0083` vs tuned BoW (`0.8829`, wins `6/10`, paired t p=`0.1254`).
3. Best HopMasked (`ta_e5` test `0.8912`) vs best tuned GCN (`ta_e5` test `0.8860`): diff `+0.0052`; best simplex ensemble `0.8912`.

### HopMasked vs. Tuned GCN (Same Features, random_602020)
| Feature | Δ (HopMasked − GCN) [95% CI] | W/T/L | p (t-test) | p (Wilcoxon) |
|---|---:|---:|---:|---:|
| `bow` | +0.0020 [-0.0058, +0.0098] | 5/2/3 | 0.5709 | 0.6232 |
| `ta_e5` | +0.0052 [-0.0024, +0.0127] | 5/0/5 | 0.1580 | 0.2324 |
| `ta_e_e5__concat` | +0.0000 [-0.0094, +0.0094] | 5/1/4 | 1.0000 | 0.9056 |

## Tuned Hyperparameters (Optuna TPE, Validation Only)
| Model | Feature | Split | Tune Val Acc | Hyperparameters |
|---|---|---|---:|---|
| `gcn` | `bow` | `planetoid` | 0.8120 | `dropout=0.7, hidden_dim=128, in_dropout=0.5, lr=0.01, weight_decay=5e-05` |
| `gcn` | `bow` | `random_602020` | 0.8882 | `dropout=0.3, hidden_dim=128, in_dropout=0.2, lr=0.01, weight_decay=0.0005` |
| `gcn` | `ta_e5` | `planetoid` | 0.8310 | `dropout=0.7, hidden_dim=64, in_dropout=0.0, lr=0.005, weight_decay=0.0005` |
| `gcn` | `ta_e5` | `random_602020` | 0.9039 | `dropout=0.7, hidden_dim=256, in_dropout=0.5, lr=0.01, weight_decay=5e-05` |
| `gcn` | `ta_e_e5__concat` | `planetoid` | 0.8480 | `dropout=0.5, hidden_dim=256, in_dropout=0.0, lr=0.01, weight_decay=0.0005` |
| `gcn` | `ta_e_e5__concat` | `random_602020` | 0.9020 | `dropout=0.3, hidden_dim=64, in_dropout=0.0, lr=0.005, weight_decay=5e-05` |
| `hopmasked` | `bow` | `planetoid` | 0.8190 | `consistency_temp=0.5, consistency_weight=0.5, drop_mask_prob=0.2, dropout=0.4, embed_dropout=0.2, in_dropout=0.6, in_weight_decay=0.002, init_residual_alpha=0.15, lr=0.001, sgc_alpha=0.5, weight_decay=0.0005` |
| `hopmasked` | `bow` | `random_602020` | 0.8909 | `consistency_temp=0.5, consistency_weight=1.0, drop_mask_prob=0.2, dropout=0.2, embed_dropout=0.5, in_dropout=0.6, in_weight_decay=0.0005, init_residual_alpha=0.15, lr=0.0005, sgc_alpha=0.3, weight_decay=5e-05` |
| `hopmasked` | `e_e5` | `planetoid` | 0.8350 | `consistency_temp=0.5, consistency_weight=1.0, drop_mask_prob=0.2, dropout=0.2, embed_dropout=0.2, in_dropout=0.2, in_weight_decay=0.0005, init_residual_alpha=0.15, lr=0.0005, sgc_alpha=0.5, weight_decay=0.0005` |
| `hopmasked` | `e_e5` | `random_602020` | 0.8983 | `consistency_temp=0.5, consistency_weight=1.0, drop_mask_prob=0.2, dropout=0.2, embed_dropout=0.2, in_dropout=0.4, in_weight_decay=0.0, init_residual_alpha=0.15, lr=0.001, sgc_alpha=0.7, weight_decay=5e-05` |
| `hopmasked` | `kea_e5__mean` | `planetoid` | 0.8290 | `consistency_temp=0.5, consistency_weight=0.5, drop_mask_prob=0.2, dropout=0.4, embed_dropout=0.2, in_dropout=0.2, in_weight_decay=0.0, init_residual_alpha=0.15, lr=0.001, sgc_alpha=0.7, weight_decay=0.0005` |
| `hopmasked` | `kea_e5__mean` | `random_602020` | 0.9039 | `consistency_temp=0.5, consistency_weight=0.5, drop_mask_prob=0.2, dropout=0.4, embed_dropout=0.2, in_dropout=0.4, in_weight_decay=0.0, init_residual_alpha=0.15, lr=0.0005, sgc_alpha=0.5, weight_decay=5e-05` |
| `hopmasked` | `kea_e5__proj_concat` | `planetoid` | 0.8280 | `consistency_temp=0.5, consistency_weight=0.5, drop_mask_prob=0.2, dropout=0.2, embed_dropout=0.2, in_dropout=0.6, in_weight_decay=0.0005, init_residual_alpha=0.15, lr=0.001, sgc_alpha=0.5, weight_decay=0.0005` |
| `hopmasked` | `kea_e5__proj_concat` | `random_602020` | 0.9067 | `consistency_temp=0.5, consistency_weight=1.0, drop_mask_prob=0.2, dropout=0.4, embed_dropout=0.2, in_dropout=0.4, in_weight_decay=0.0, init_residual_alpha=0.15, lr=0.0005, sgc_alpha=0.5, weight_decay=0.0005` |
| `hopmasked` | `ta_e5` | `planetoid` | 0.8350 | `consistency_temp=0.5, consistency_weight=0.5, drop_mask_prob=0.2, dropout=0.2, embed_dropout=0.2, in_dropout=0.6, in_weight_decay=0.0005, init_residual_alpha=0.15, lr=0.001, sgc_alpha=0.3, weight_decay=0.0005` |
| `hopmasked` | `ta_e5` | `random_602020` | 0.9094 | `consistency_temp=0.5, consistency_weight=1.0, drop_mask_prob=0.2, dropout=0.4, embed_dropout=0.5, in_dropout=0.4, in_weight_decay=0.0005, init_residual_alpha=0.15, lr=0.001, sgc_alpha=0.7, weight_decay=5e-05` |
| `hopmasked` | `ta_e_e5__concat` | `planetoid` | 0.8500 | `consistency_temp=0.5, consistency_weight=1.0, drop_mask_prob=0.2, dropout=0.4, embed_dropout=0.2, in_dropout=0.4, in_weight_decay=0.002, init_residual_alpha=0.15, lr=0.0005, sgc_alpha=0.5, weight_decay=5e-05` |
| `hopmasked` | `ta_e_e5__concat` | `random_602020` | 0.9104 | `consistency_temp=0.5, consistency_weight=0.5, drop_mask_prob=0.2, dropout=0.2, embed_dropout=0.5, in_dropout=0.4, in_weight_decay=0.0005, init_residual_alpha=0.15, lr=0.0005, sgc_alpha=0.3, weight_decay=5e-05` |
| `hopmasked` | `ta_e_e5__mean` | `planetoid` | 0.8430 | `consistency_temp=0.5, consistency_weight=0.5, drop_mask_prob=0.2, dropout=0.2, embed_dropout=0.2, in_dropout=0.2, in_weight_decay=0.002, init_residual_alpha=0.15, lr=0.001, sgc_alpha=0.3, weight_decay=0.0005` |
| `hopmasked` | `ta_e_e5__mean` | `random_602020` | 0.9094 | `consistency_temp=0.5, consistency_weight=0.5, drop_mask_prob=0.2, dropout=0.4, embed_dropout=0.5, in_dropout=0.2, in_weight_decay=0.0005, init_residual_alpha=0.15, lr=0.0005, sgc_alpha=0.7, weight_decay=0.0005` |
| `hopmasked` | `ta_e_e5__proj_concat` | `planetoid` | 0.8380 | `consistency_temp=0.5, consistency_weight=0.5, drop_mask_prob=0.2, dropout=0.2, embed_dropout=0.2, in_dropout=0.4, in_weight_decay=0.0, init_residual_alpha=0.15, lr=0.001, sgc_alpha=0.5, weight_decay=0.0005` |
| `hopmasked` | `ta_e_e5__proj_concat` | `random_602020` | 0.9104 | `consistency_temp=0.5, consistency_weight=1.0, drop_mask_prob=0.2, dropout=0.4, embed_dropout=0.5, in_dropout=0.4, in_weight_decay=0.0, init_residual_alpha=0.15, lr=0.001, sgc_alpha=0.7, weight_decay=5e-05` |
