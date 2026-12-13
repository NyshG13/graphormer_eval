# Cora LLM Feature Integration — Final Results

Model config: `HopMaskedTransformerModel` (`K=4`, `hop_mode=file`, `cora_4hops_ego_biased_8heads.json`, `d=128`, `H=8`, `L=2`, `ffn_ratio=2.0`), 10 seeds per split.

## LLM & KEA Metadata
- **LLM zero-shot accuracy (Planetoid test)**: 0.6690
- **LLM zero-shot accuracy (60/20/20 test)**: 0.6856 ± 0.0136
- **LLM zero-shot accuracy (all 2708 nodes)**: 0.6776
- **Prediction parse failures**: 15 / 2708
- **KEA status**: `run` (backend=`hf`, model=`Qwen/Qwen2.5-7B-Instruct`)

## Table 1: Planetoid Public Split (140 / 500 / 1000, 10 seeds)
| Feature / Ensemble | HopMasked Test Acc | GCN Test Acc | Val Acc | Feature Dim |
|---|---:|---:|---:|---:|
| `bow` | 0.8226 ± 0.0063 | 0.8210 ± 0.0061 | 0.8156 ± 0.0052 | 1433 |
| `ta_minilm` | 0.8112 ± 0.0066 | — | 0.8122 ± 0.0058 | 384 |
| `ta_e5` | 0.8264 ± 0.0090 | 0.8332 ± 0.0062 | 0.8292 ± 0.0047 | 1024 |
| `e_e5` | 0.8164 ± 0.0069 | — | 0.8248 ± 0.0054 | 1024 |
| `ta_e_e5` | 0.8321 ± 0.0066 | 0.8388 ± 0.0024 | 0.8406 ± 0.0061 | 2048 |
| `kea_e5` | 0.8200 ± 0.0062 | — | 0.8156 ± 0.0056 | 2048 |
| `p` | 0.7715 ± 0.0055 | — | 0.7696 ± 0.0037 | 21 |
| `tape_lm_ta` | 0.4311 ± 0.1760 | — | 0.4318 ± 0.1706 | 768 |
| `tape_lm_e` | 0.6426 ± 0.1474 | — | 0.6482 ± 0.1452 | 768 |
| `ens_e5` | 0.8274 ± 0.0042 | — | 0.8312 ± 0.0066 | ensemble |
| `ens_tape_lm` | 0.7621 ± 0.0190 | — | 0.7616 ± 0.0156 | ensemble |

**Best by validation (Planetoid):** `ta_e_e5` — val = 0.8406 ± 0.0061, test = 0.8321 ± 0.0066

## Table 2: Random 60/20/20 Split (10 fixed splits × paired seed)
| Feature / Ensemble | HopMasked Test Acc | GCN Test Acc | Val Acc | Feature Dim |
|---|---:|---:|---:|---:|
| `bow` | 0.8812 ± 0.0117 | 0.8827 ± 0.0077 | 0.8943 ± 0.0145 | 1433 |
| `ta_minilm` | 0.8836 ± 0.0109 | — | 0.8954 ± 0.0135 | 384 |
| `ta_e5` | 0.8890 ± 0.0142 | 0.8836 ± 0.0140 | 0.9054 ± 0.0142 | 1024 |
| `e_e5` | 0.8792 ± 0.0123 | — | 0.8909 ± 0.0107 | 1024 |
| `ta_e_e5` | 0.8882 ± 0.0112 | 0.8864 ± 0.0125 | 0.9043 ± 0.0135 | 2048 |
| `kea_e5` | 0.8886 ± 0.0119 | — | 0.9052 ± 0.0146 | 2048 |
| `p` | 0.8225 ± 0.0179 | — | 0.8279 ± 0.0182 | 21 |
| `tape_lm_ta` | 0.8626 ± 0.0139 | — | 0.8702 ± 0.0118 | 768 |
| `tape_lm_e` | 0.8634 ± 0.0131 | — | 0.8721 ± 0.0074 | 768 |
| `ens_e5` | 0.8877 ± 0.0122 | — | 0.8922 ± 0.0129 | ensemble |
| `ens_tape_lm` | 0.8821 ± 0.0157 | — | 0.8861 ± 0.0074 | ensemble |

**Best by validation (60/20/20):** `ta_e5` — val = 0.9054 ± 0.0142, test = 0.8890 ± 0.0142

## Validation-Tuned Hyperparameters
| Split:Feature | lr | weight_decay | embed_dropout | tune val acc |
|---|---:|---:|---:|---:|
| `planetoid:bow` | 0.001 | 0.0005 | 0.2 | 0.8180 |
| `planetoid:e_e5` | 0.0005 | 0.0005 | 0.2 | 0.8200 |
| `planetoid:kea_e5` | 0.0005 | 0.0005 | 0.5 | 0.8200 |
| `planetoid:p` | 0.0005 | 0.0005 | 0.2 | 0.7660 |
| `planetoid:ta_e5` | 0.001 | 0.0005 | 0.2 | 0.8320 |
| `planetoid:ta_e_e5` | 0.001 | 0.0005 | 0.2 | 0.8460 |
| `planetoid:ta_minilm` | 0.0005 | 0.0005 | 0.2 | 0.8240 |
| `planetoid:tape_lm_e` | 0.001 | 0.0005 | 0.2 | 0.7320 |
| `planetoid:tape_lm_ta` | 0.001 | 5e-05 | 0.2 | 0.6320 |
| `random_602020:bow` | 0.0005 | 0.0005 | 0.5 | 0.9002 |
| `random_602020:e_e5` | 0.001 | 0.0005 | 0.2 | 0.9039 |
| `random_602020:kea_e5` | 0.0005 | 0.0005 | 0.2 | 0.9150 |
| `random_602020:p` | 0.001 | 0.0005 | 0.2 | 0.8410 |
| `random_602020:ta_e5` | 0.0005 | 0.0005 | 0.2 | 0.9187 |
| `random_602020:ta_e_e5` | 0.001 | 0.0005 | 0.5 | 0.9224 |
| `random_602020:ta_minilm` | 0.0005 | 0.0005 | 0.5 | 0.9020 |
| `random_602020:tape_lm_e` | 0.0005 | 0.0005 | 0.2 | 0.8780 |
| `random_602020:tape_lm_ta` | 0.0005 | 0.0005 | 0.2 | 0.8780 |
