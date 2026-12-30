"""Default configurations (the pilot). Tuned ones come in phase 4.

Each starts from the authors' own config. Changes made for this benchmark:
  gatedgcn    12 layers of width 80 instead of 5 of width 138: with 5 layers no
              signal further than 5 edges can reach t, so k = 6 and 10 would only
              measure that limit. Node head as in GPS (3-layer MLP).
  gps         PATTERN config with RWSE (settings of the ZINC config) in place of LapPE.
  grit        PATTERN config unchanged.
  graphormer  graphormer_slim with the dropouts of the official zinc.sh, and path
              edges up to 20 instead of 5, for the same reason as GatedGCN's depth.
  ours        the official config fixed in phase 0.
lr / wd are the authors' values.
"""
HEAD = {"gnn.head": "synth_target_node", "dataset.edge_encoder": True,
        "dataset.edge_encoder_name": "SynthLinearEdge", "dataset.node_encoder": True}

DEFAULT = {
    "ours": dict(flags={}, lr=1e-3, wd=3e-4),
    "gatedgcn": dict(
        repo="GraphGPS", package="graphgps", yaml="configs/GatedGCN/peptides-func-GatedGCN.yaml",
        set={**HEAD, "dataset.node_encoder_name": "LinearNode", "gnn.layers_mp": 12,
             "gnn.dim_inner": 80, "gnn.layers_post_mp": 3}, lr=1e-3, wd=0.0),
    "gps": dict(
        repo="GraphGPS", package="graphgps", yaml="configs/GPS/pattern-GPS.yaml",
        set={**HEAD, "dataset.node_encoder_name": "LinearNode+RWSE",
             "posenc_LapPE.enable": False, "posenc_RWSE.enable": True,
             "posenc_RWSE.model": "Linear", "posenc_RWSE.dim_pe": 28,
             "posenc_RWSE.raw_norm_type": "BatchNorm"},
        rwse_steps=20, lr=5e-4, wd=1e-5),
    "grit": dict(
        repo="GRIT", package="grit", yaml="configs/GRIT/pattern-GRIT-RRWP.yaml",
        set=dict(HEAD), lr=5e-4, wd=1e-5),
    "graphormer": dict(args=dict(multi_hop_max_dist=20, dropout=0.0, attention_dropout=0.1, act_dropout=0.1),
                       lr=2e-4, wd=0.01),
}
MODELS = list(DEFAULT)

# Shared by all models.
TRAIN = dict(batch_size=32, max_epochs=100, patience=30, warmup=0.05, clip=1.0)
