"""Default configurations (the pilot) and the phase 4 search space (SEARCH, at the end).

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
import copy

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


# ------------------------------------------------------------------ phase 4 search
def _with(model, **change):
    """The default configuration with some values replaced (dicts are merged)."""
    c = copy.deepcopy(DEFAULT[model])
    for k, v in change.items():
        c[k] = {**c[k], **v} if isinstance(v, dict) else v
    return c


# Head layouts of our model. All cover distances 1..20 and have one global head.
SINGLE = {}                                                           # 21 heads, 4 wide
PAIRS = {"hop_mode": "contiguous", "num_heads": 11, "hidden_dim": 88}   # 2 distances each
BLOCKS = {"hop_mode": "contiguous", "num_heads": 8, "hidden_dim": 88}   # about 3 each
LAYOUTS = {21: "single (21 heads)", 11: "2 distances per head (11 heads)",
           8: "contiguous blocks (8 heads)"}


def layout(cfg):
    return LAYOUTS[cfg["flags"].get("num_heads", 21)]


def _ours(shape, dropout, lr, wd=3e-4):
    return _with("ours", flags={**shape, "dropout": dropout}, lr=lr, wd=wd)


def _gated(layers, width, dropout, lr=1e-3, wd=0.0):
    return _with("gatedgcn", lr=lr, wd=wd, set={
        "gnn.layers_mp": layers, "gnn.dim_inner": width, "gnn.dropout": dropout})


def _gps(steps, dropout=0.0, attn=0.5, lr=5e-4, wd=1e-5, layers=6, width=64):
    return _with("gps", rwse_steps=steps, lr=lr, wd=wd, set={
        "gt.dropout": dropout, "gnn.dropout": dropout, "gt.attn_dropout": attn,
        "gt.layers": layers, "gt.dim_hidden": width, "gnn.dim_inner": width})


def _grit(steps, dropout=0.0, attn=0.2, lr=5e-4, wd=1e-5):
    return _with("grit", lr=lr, wd=wd, set={
        "posenc_RRWP.ksteps": steps, "gt.dropout": dropout, "gnn.dropout": dropout,
        "gt.attn_dropout": attn})


def _graphormer(dist, dropout=0.0, lr=2e-4, wd=0.01, **shape):
    return _with("graphormer", args=dict(multi_hop_max_dist=dist, dropout=dropout, **shape),
                 lr=lr, wd=wd)


# 8 configurations per model, the same 8 on every task, all with 300-500k parameters.
# Number 0 is the default: its runs are the pilot's, not repeated.
SEARCH = {
    "ours": [
        DEFAULT["ours"],
        _ours(PAIRS, 0.1, 1e-3), _ours(BLOCKS, 0.1, 1e-3),
        _ours(SINGLE, 0.2, 5e-4, 1e-2), _ours(PAIRS, 0.2, 5e-4, 1e-2),
        _ours(BLOCKS, 0.2, 5e-4, 1e-2),
        _ours(SINGLE, 0.1, 2e-3), _ours(PAIRS, 0.1, 2e-3)],
    "gatedgcn": [
        DEFAULT["gatedgcn"],
        _gated(4, 138, 0.1), _gated(8, 98, 0.1), _gated(12, 80, 0.2, wd=1e-2),
        _gated(20, 62, 0.0), _gated(20, 62, 0.2, wd=1e-2), _gated(20, 62, 0.1, lr=5e-4),
        _gated(24, 56, 0.1)],
    "gps": [
        DEFAULT["gps"],
        _gps(8), _gps(16), _gps(32),
        _gps(16, dropout=0.2, lr=1e-3, wd=1e-2), _gps(32, dropout=0.2, attn=0.2, wd=1e-2),
        _gps(16, attn=0.1, lr=1e-3), _gps(20, dropout=0.1, attn=0.2, layers=10, width=52)],
    "grit": [
        DEFAULT["grit"],
        _grit(8), _grit(16), _grit(24),
        _grit(16, dropout=0.2, wd=1e-2), _grit(24, dropout=0.1, lr=1e-3, wd=1e-2),
        _grit(16, lr=1e-3), _grit(24, dropout=0.1, attn=0.5)],
    "graphormer": [
        DEFAULT["graphormer"],
        _graphormer(5), _graphormer(20, lr=5e-4), _graphormer(20, lr=1e-3),
        _graphormer(20, dropout=0.1, lr=5e-4), _graphormer(5, dropout=0.1, lr=5e-4),
        _graphormer(20, lr=5e-4, encoder_layers=6, encoder_embed_dim=112,
                    encoder_ffn_embed_dim=112),
        _graphormer(20, dropout=0.1, lr=1e-3, wd=0.1)],
}


# ------------------------------------------------------------------ phase 5
SEEDS = (1, 2, 3)                      # seed 0 chose the configurations, so it is not reused
ABLATIONS = {"nopath": "path embeddings off", "nomask": "hop masks off"}


def ablate(cfg, what):
    """Our model with one part removed; everything else, tuning included, is unchanged.
    nopath  no path embeddings. They are its only access to edge features.
    nomask  all heads global. The path embeddings keep their distance embedding."""
    c = copy.deepcopy(cfg)
    if what == "nopath":
        c["flags"]["use_path_embeddings"] = False
    elif what == "nomask":
        c["flags"]["num_global_heads"] = c["flags"].get("num_heads", 21)
    else:
        raise ValueError(what)
    return c


# ------------------------------------------------------- official recipes (experiment 1)
# The authors' own settings, not tuned here. Sources and every change: BASELINES.md.
# decay_all: weight decay on all parameters, as in the official optimisers. No early stopping.
_COSINE = dict(batch_size=32, max_epochs=100, warmup=0.05, clip=1.0, schedule="cosine")
OFFICIAL = {
    "gatedgcn": dict(
        cfg=dict(repo="GraphGPS", package="graphgps",
                 yaml="configs/GatedGCN/vocsuperpixels-GatedGCN.yaml",
                 set={**HEAD, "dataset.node_encoder_name": "LinearNode", "gnn.dim_inner": 107},
                 lr=5e-4, wd=0.0),
        hp=dict(batch_size=32, max_epochs=500, clip=None, schedule="plateau", factor=0.5,
                plateau_patience=10, end_lr=1e-5)),
    "gps": dict(cfg=DEFAULT["gps"], hp=_COSINE),
    "grit": dict(cfg=DEFAULT["grit"], hp=_COSINE),
    "graphormer": dict(
        cfg=DEFAULT["graphormer"],
        hp=dict(batch_size=64, max_epochs=500, warmup=0.15, clip=5.0, schedule="linear",
                end_lr=1e-9)),
}
for _r in OFFICIAL.values():
    _r["hp"] = dict(_r["hp"], patience=10 ** 9, decay_all=True)
# Graphormer with the official number of steps, and a look at the test set on the way.
LONG = dict(cfg=OFFICIAL["graphormer"]["cfg"], hp=dict(
    OFFICIAL["graphormer"]["hp"], total_steps=400_000,
    milestones=[16_000, 50_000, 100_000, 200_000, 400_000]))
