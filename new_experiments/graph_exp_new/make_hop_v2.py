# make_hop_v2.py
"""
Generate the revised trainer, model, and metrics from the original files
posted in the conversation.

Usage:
    python make_hop_v2.py your_original_training_script.py

Inputs, in the same directory as that training script:
    model_hop_masked_light.py
    metrics.py

Outputs:
    train_hop_v2.py
    model_hop_masked_light_v2.py
    metrics_hop_v2.py
"""
from __future__ import annotations

import argparse
from pathlib import Path


def once(text, old, new):
    n = text.count(old)
    if n != 1:
        raise RuntimeError(
            f"Expected one match, found {n}. No output generated.\n"
            f"Anchor: {old[:200]!r}"
        )
    return text.replace(old, new, 1)


def span(text, start, end, replacement):
    """Replace from start (included) to end (excluded), preserving end."""
    if text.count(start) != 1:
        raise RuntimeError(f"Non-unique or missing start: {start!r}")
    i = text.index(start)
    j = text.find(end, i + len(start))
    if j == -1:
        raise RuntimeError(f"Missing end after {start!r}: {end!r}")
    return text[:i] + replacement + text[j:]


METRICS_ADDITIONS = '''

# ================================================================
# PCQM v2: training pairs, optional pair correction, graph-wise raw MRR
# ================================================================

def pcqm_pair_logits(h, edge_index, batch, pair_bias=None):
    """Logits for selected pairs. h uses PyG's flat node order."""
    i, j = edge_index
    out = (h[i] * h[j]).sum(-1)
    if pair_bias is not None:
        g = batch.batch[i]
        offset = batch.ptr[g]
        out = out + pair_bias[g, i - offset, j - offset]
    return out


def build_clean_link_targets(batch, num_neg_per_pos=1):
    """Same source as each positive; sample uniformly among eligible tails.

    Exclude self and all known positive contacts, in both orientations.
    Use replacement, as in independent negative draws. If a source has no
    eligible tail, retain its positive but do not manufacture a negative.
    """
    if num_neg_per_pos < 0:
        raise ValueError("num_neg_per_pos must be nonnegative")

    pos = batch.edge_label_index[:, batch.edge_label.reshape(-1) == 1]
    g = batch.batch[pos[0]]
    n = batch.ptr[1:] - batch.ptr[:-1]
    N = int(n.max().item())
    src = pos[0] - batch.ptr[g]
    dst = pos[1] - batch.ptr[g]

    blocked = torch.zeros(
        (n.numel(), N, N), dtype=torch.bool, device=pos.device
    )
    blocked[g, src, dst] = True
    blocked[g, dst, src] = True

    tails = torch.arange(N, device=pos.device)[None, :]
    ok = (
        (tails < n[g][:, None])
        & (tails != src[:, None])
        & ~blocked[g, src]
    )
    take = ok.any(-1)
    heads = pos[0, take]
    neg = pos[:, :0]
    if heads.numel() and num_neg_per_pos:
        draw = torch.multinomial(
            ok[take].float(), num_neg_per_pos, replacement=True
        )
        neg = torch.stack((
            heads.repeat_interleave(num_neg_per_pos),
            (draw + batch.ptr[g[take]][:, None]).reshape(-1),
        ))

    edges = torch.cat((pos, neg), dim=1)
    labels = torch.cat((
        torch.ones(pos.size(1), device=pos.device),
        torch.zeros(neg.size(1), device=pos.device),
    ))
    return edges, labels


@torch.no_grad()
def pcqm_graph_mrr(h, batch, pair_bias=None):
    """One raw MRR per graph, following the supplied Exphormer excerpt.

    Positive is placed in column zero. Other tails are in local node order.
    Only the target itself is removed from the negative candidate list.
    Self and other true tails stay. Use the existing argsort-based _eval_mrr,
    not strict-greater rank. Graphs without positives contribute zero.
    """
    pos = batch.edge_label_index[:, batch.edge_label.reshape(-1) == 1]
    graph_of_pos = batch.batch[pos[0]]
    ptr = batch.ptr.tolist()
    result = []

    for g, (lo, hi) in enumerate(zip(ptr, ptr[1:])):
        ij = pos[:, graph_of_pos == g] - lo
        if ij.size(1) == 0:
            result.append(h.new_zeros(()))
            continue

        z = h[lo:hi].float()
        scores = z @ z.T
        n = hi - lo
        if pair_bias is not None:
            scores = scores + pair_bias[g, :n, :n].float()

        i, j = ij
        rows = scores[i]
        pred_pos = rows.gather(1, j[:, None]).squeeze(1)
        keep = torch.ones_like(rows, dtype=torch.bool)
        keep.scatter_(1, j[:, None], False)
        pred_neg = rows[keep].reshape(i.numel(), n - 1)
        result.append(_eval_mrr(pred_pos, pred_neg).mean())

    return torch.stack(result)
'''


LINK_EPOCH = '''def _run_link_epoch(model, loader, task, device, optimizer=None, scheduler=None,
                    grad_clip=1.0, amp=False):
    """Raw metric: mean of per-graph Exphormer-style raw MRR.

    Historical filtered/ext_filtered modes retain their original per-positive
    aggregation and are supported with the original dot decoder only.
    """
    from metrics_hop_v2 import (
        build_link_targets, build_clean_link_targets, pcqm_pair_logits,
        pcqm_graph_mrr, link_reciprocal_ranks,
    )

    is_train = optimizer is not None
    model.train(is_train)
    mode = getattr(task, "mrr_mode", "raw")
    num_neg = getattr(task, "link_num_neg", 1)
    sampler = getattr(task, "link_negatives", "legacy")
    build_pairs = (build_clean_link_targets if sampler == "clean"
                   else build_link_targets)

    losses = []
    rr_total = torch.zeros((), dtype=torch.float64, device=device)
    rr_count = 0
    for batch in loader:
        pyg, dm, nm, path_data = _move_batch_to_device(
            batch, device, model.max_hops
        )
        if path_data is not None:
            pyg.path_data = path_data
        if is_train:
            optimizer.zero_grad()

        with torch.set_grad_enabled(is_train):
            with torch.autocast(
                device_type="cuda", dtype=torch.bfloat16,
                enabled=amp and str(device).startswith("cuda"),
            ):
                h, _, aux, pair_bias = model(pyg, dm, nm)

            h = h.float()
            edges, labels = build_pairs(pyg, num_neg_per_pos=num_neg)
            logits = pcqm_pair_logits(h, edges, pyg, pair_bias)
            loss = (task.loss_fn(logits, labels.float()) if labels.numel()
                    else logits.sum() * 0.0) + aux.float()

        if is_train:
            loss.backward()
            if grad_clip is not None and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()

        losses.append(loss.detach())
        if mode == "raw":
            rr = pcqm_graph_mrr(h.detach(), pyg, pair_bias)
        elif pair_bias is None:
            rr = link_reciprocal_ranks(h.detach(), pyg, mode)
        else:
            raise ValueError("dot_path is implemented for raw MRR only")
        rr_total += rr.double().sum()
        rr_count += rr.numel()

    mean_loss = torch.stack(losses).mean().item() if losses else 0.0
    return mean_loss, (rr_total.item() / rr_count if rr_count else 0.0)


'''


NEW_FLAGS = '''    p.add_argument("--random_global_prob", type=float, default=0.0,
                   help="Exact train-time probability of global promotion.")
    p.add_argument("--missing_shell", choices=["self", "legacy_global"],
                   default="self")
    p.add_argument("--shell_beta", type=float, default=0.0,
                   help="Subtract beta * log(shell size) in restricted heads.")
    p.add_argument("--path_gates", choices=["tied", "split"], default="tied")
    p.add_argument("--path_channels", choices=["kv", "k", "v", "off"],
                   default="kv")
    p.add_argument("--continuous_edge_width", choices=["legacy", "observed"],
                   default="legacy")
    p.add_argument("--link_decoder", choices=["dot", "dot_path"], default="dot")
    p.add_argument("--link_negatives", choices=["legacy", "clean"],
                   default="legacy")
'''


def make_trainer(t):
    t = once(t, "from metrics import build_task,", "from metrics_hop_v2 import build_task,")
    t = once(t, "from model_hop_masked_light import HopMaskedTransformerModel",
             "from model_hop_masked_light_v2 import HopMaskedTransformerModel")
    t = span(t, '    p.add_argument("--random_global_prob",',
             '    p.add_argument("--amp",', NEW_FLAGS)
    t = span(t, "def _run_link_epoch(", "def run_epoch(", LINK_EPOCH)

    t = once(t, "    task.link_num_neg = args.link_num_neg",
             """    task.link_num_neg = args.link_num_neg
    task.link_negatives = args.link_negatives
    if args.link_decoder == "dot_path" and args.mrr_mode != "raw":
        raise ValueError("--link_decoder dot_path requires --mrr_mode raw")""")

    t = once(t, "    model = HopMaskedTransformerModel(",
             '''    edge_dim = dataset_info.get("edge_feat_dim")
    if (args.continuous_edge_width == "observed"
            and dataset_info["node_encoder"] == "linear"):
        ds = getattr(train_loader.dataset, "pyg_dataset", train_loader.dataset)
        e = getattr(ds[0], "edge_attr", None)
        if e is not None:
            edge_dim = 1 if e.ndim == 1 else int(e.shape[-1])

    model = HopMaskedTransformerModel(''')
    t = once(t, 'edge_feat_dim=dataset_info.get("edge_feat_dim"),',
             'edge_feat_dim=edge_dim,')
    t = once(t, '        random_global_prob=args.random_global_prob,',
             '''        random_global_prob=args.random_global_prob,
        missing_shell=args.missing_shell,
        shell_beta=args.shell_beta,
        path_gates=args.path_gates,
        path_channels=args.path_channels,
        link_decoder=args.link_decoder,''')

    # Original ratio is for K; print V separately for split-gate runs.
    t = once(t, '        print(hdr, flush=True)',
             '''        if hasattr(m, "path_v_scale"):
            hdr += f" | V gate = {m.path_v_scale.item():+.4f}"
        print(hdr, flush=True)''')
    return t


def make_model(m):
    # Split into class sections to avoid modifying MultiHopMaskedMHA or
    # identically named arguments in unrelated classes.
    mixer_start = m.index("class DynamicCrossHopMixer(")
    mixer_end = m.index("def parse_path_node_terms(", mixer_start)
    mix = m[mixer_start:mixer_end]

    mix = span(mix, "        if head_valid_mask is not None:\n            key_invalid",
               "        attn = self.drop(attn)", '''        if head_valid_mask is None:
            attn = F.softmax(attn, dim=-1)
        elif head_valid_mask.ndim == 2:
            # Exact historical graph-level mixer mask.
            attn = attn.masked_fill(~head_valid_mask[:, None, None, :], _NEG_INF)
            attn = torch.nan_to_num(F.softmax(attn, dim=-1), nan=0.0)
        else:
            # B,N,H: missing sources cannot contribute to a mix.
            valid_keys = head_valid_mask[:, :, None, :]
            attn = attn.masked_fill(~valid_keys, torch.finfo(attn.dtype).min)
            attn = F.softmax(attn, dim=-1).masked_fill(~valid_keys, 0.0)
''')
    mix = once(mix,
               "            out = out * head_valid_mask.unsqueeze(1).unsqueeze(-1).to(out.dtype)",
               '''            mask = (head_valid_mask[:, None, :, None]
                    if head_valid_mask.ndim == 2 else head_valid_mask[..., None])
            out = out * mask.to(out.dtype)''')
    m = m[:mixer_start] + mix + m[mixer_end:]

    a0 = m.index("class HopMaskedMHA(")
    a1 = m.index("class MultiHopMaskedMHA(", a0)
    a = m[a0:a1]
    a = once(a, "        self.collect_stats = False",
             '''        self.path_channels = "kv"
        self.routing_observer = None
        self.collect_stats = False''')
    a = once(a, "        hop_tag: Optional[torch.Tensor] = None,\n    ) -> torch.Tensor:",
             """        hop_tag: Optional[torch.Tensor] = None,
        shell_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:""")

    a = span(a, "        # Add path embeddings contribution to scores",
             "        key_pad =", '''        if shell_bias is not None:
            scores = scores + shell_bias.to(scores.dtype)

        # A reference to pre-path scores is kept ONLY during diagnostics.
        pre_path = scores if self.routing_observer is not None else None
        P_raw = None
        if path_embeddings is not None:
            P_raw = path_embeddings.view(B, N, N, H, Dh)
            if self.path_channels in ("kv", "k"):
                path_scores = torch.einsum("bhid,bijhd->bhij", q, P_raw) * (
                    self.path_gate_scale / math.sqrt(Dh))
                scores = scores + path_scores

''')
    a = once(a, "        if self.training and self.attn_drop.p > 0:",
             '''        if self.routing_observer is not None:
            with torch.no_grad():
                valid = (per_head_mask & node_mask[:, None, :, None]
                         & node_mask[:, None, None, :])
                s0 = pre_path.masked_fill(~valid, _NEG_INF)
                base = torch.nan_to_num(F.softmax(s0, dim=-1), nan=0.0)
                self.routing_observer(attn.detach(), base, valid, node_mask)

        if self.training and self.attn_drop.p > 0:''')
    a = once(a, """        if path_embeddings is not None:
            path_v = torch.einsum('bhij,bijhd->bhid', attn, P_raw) * self.path_gate_scale""",
             """        if P_raw is not None and self.path_channels in ("kv", "v"):
            gv = getattr(self, "path_v_scale", self.path_gate_scale)
            path_v = torch.einsum('bhij,bijhd->bhid', attn, P_raw) * gv""")

    # Preserve the original P-norm diagnostics in K-only runs as well.
    a = once(a, "P_raw if path_v is not None else None, path_v)",
             "P_raw, (torch.zeros_like(out) if P_raw is not None and path_v is None else path_v))")
    m = m[:a0] + a + m[a1:]

    l0 = m.index("class HopMaskedTransformerLayer(")
    l1 = m.index("class PostGATv2Block(", l0)
    layer = m[l0:l1]
    layer = once(layer, "                hop_index: Optional[torch.Tensor] = None):",
                 """                hop_index: Optional[torch.Tensor] = None,
                shell_bias: Optional[torch.Tensor] = None):""")
    layer = once(layer, "head_valid_mask=head_valid_mask, hop_tag=hop_tag)",
                 "head_valid_mask=head_valid_mask, hop_tag=hop_tag, shell_bias=shell_bias)")
    m = m[:l0] + layer + m[l1:]

    t0 = m.index("class HopMaskedTransformerModel(")
    top = m[t0:]
    top = once(top, '        path_rebuild: str = "none",\n    ):',
               '''        path_rebuild: str = "none",
        missing_shell: str = "self",
        shell_beta: float = 0.0,
        path_gates: str = "tied",
        path_channels: str = "kv",
        link_decoder: str = "dot",
    ):''')
    top = span(top, "        # Training-time augmentation:", "        # Hop-to-head assignment",
               '''        self.random_global_prob = (0.0 if random_global_prob is None
                                   else float(random_global_prob))
        if not 0.0 <= self.random_global_prob <= 1.0:
            raise ValueError("random_global_prob must lie in [0,1]")
        if missing_shell not in ("self", "legacy_global"):
            raise ValueError("Unknown missing-shell policy")
        self.missing_shell = missing_shell
        self.shell_beta = float(shell_beta)

        if self.shell_beta and (multihop_attn or mask_type != "shortest_path"
                                or random_mask != "off" or missing_shell != "self"):
            raise ValueError("shell_beta needs unshuffled shortest-path union "
                             "heads with --missing_shell self")
        if multihop_attn and (path_gates != "tied" or path_channels != "kv"):
            raise ValueError("New K/V options are for ordinary hop attention")
        if link_decoder == "dot_path" and (
                task_level != "link" or not use_path_embeddings):
            raise ValueError("dot_path needs a link task with path embeddings")

''')
    top = once(top, "        used = [",
               '''        for hs in self.per_layer_hop_sets:
            if len(hs) != self.num_heads:
                raise ValueError(f"Got {len(hs)} hop sets for {self.num_heads} "
                                 "heads; check the assignment and max_hops")

        used = [''')

    top = once(top, "        self.layers = nn.ModuleList(layers)",
               '''        self.layers = nn.ModuleList(layers)
        if not multihop_attn:
            for layer in self.layers:
                layer.attn.path_channels = path_channels
                if use_path_embeddings and path_gates == "split":
                    layer.attn.path_v_scale = nn.Parameter(torch.zeros(1))''')

    # Instantiate after the ordinary encoder/head: fixed-seed initialization
    # of the common dot and dot_path backbone is therefore unchanged.
    top = once(top, "    def _hop_membership(",
               '''        self.path_pair_readout = None
        if link_decoder == "dot_path":
            self.path_pair_readout = nn.Linear(hidden_dim, 1, bias=False)
            nn.init.zeros_(self.path_pair_readout.weight)

    def _hop_membership(''')

    top = once(top, """        eye = torch.eye(N, device=dist_masks.device, dtype=torch.bool)
        non_self = out & ~eye[None, None]
        has_nonself = non_self.any(dim=-1).any(dim=-1)
        out[~has_nonself] = True""",
               """        if self.missing_shell == "legacy_global":
            eye = torch.eye(N, device=out.device, dtype=torch.bool)
            has_nonself = (out & ~eye[None, None]).any(-1).any(-1)
            out[~has_nonself] = True""")

    top = once(top, "            base_masks = {}",
               '''            shell_cost = None
            if self.shell_beta:
                # For a restricted union head, each included shell is complete.
                # Therefore its log-count is shared across all restricted heads.
                log_counts = mask_source.sum(-1).clamp_min_(1).log_()  # B,K,N
                shell_index = mask_source.argmax(1)                   # B,N,N
                shell_cost = log_counts.transpose(1, 2).gather(2, shell_index)
                # All-zero pairs map to shell 0, but are never attended by a
                # restricted head. Global/promoted heads get zero correction.

            base_masks = {}''')
    top = once(top, "                if self.training and self.random_global_prob > 0:",
               """                random_global = None
                if self.training and self.random_global_prob > 0:""")

    top = span(top, "                head_valid_mask = None",
               "                adj_blend_bias_layer =", '''                head_valid_mask = None
                if self._use_cross_hop:
                    eye = torch.eye(x.size(1), device=x.device, dtype=torch.bool)
                    nonself = per_head_mask & ~eye[None, None]
                    if self.missing_shell == "legacy_global":
                        # Preserve the original B,H mask exactly for old ckpts.
                        head_valid_mask = nonself.any(-1).any(-1)
                    else:
                        pair = nm[:, None, :, None] & nm[:, None, None, :]
                        has_other = (nonself & pair).any(-1).transpose(1, 2)
                        intentional = torch.tensor(
                            [s is None or set(s) == {0} for s in hs],
                            dtype=torch.bool, device=x.device,
                        )[None, None, :]
                        if random_global is not None:
                            intentional = intentional | random_global[:, None, :]
                        head_valid_mask = nm[:, :, None] & (has_other | intentional)

                shell_bias = None
                if shell_cost is not None:
                    restricted = torch.tensor([s is not None for s in hs],
                                              device=x.device, dtype=torch.bool)[None, :]
                    if random_global is not None:
                        restricted = restricted & ~random_global
                    shell_bias = (-self.shell_beta * shell_cost[:, None]
                                  * restricted[:, :, None, None])

''')
    top = once(top, "                         hop_tag=hop_tags[layer_idx])",
               "                         hop_tag=hop_tags[layer_idx], shell_bias=shell_bias)")
    top = once(top, '''        if self.task_level in ("node", "link"):
            return self.head(node_emb), node_emb, aux_loss, None''',
               '''        if self.task_level in ("node", "link"):
            pair_bias = None
            if self.path_pair_readout is not None:
                b = self.path_pair_readout(path_embeddings).squeeze(-1).float()
                pair_bias = 0.5 * (b + b.transpose(1, 2))
            return self.head(node_emb), node_emb, aux_loss, pair_bias''')
    return m[:t0] + top


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("original_trainer", type=Path)
    cli = ap.parse_args()
    trainer = cli.original_trainer.resolve()
    root = trainer.parent
    if trainer.name == "train_hop_v2.py":
        ap.error("Pass the original trainer, not the generated v2 trainer")

    output = {
        "metrics_hop_v2.py":
            (root / "metrics.py").read_text(encoding="utf-8") + METRICS_ADDITIONS,
        "model_hop_masked_light_v2.py":
            make_model((root / "model_hop_masked_light.py").read_text(encoding="utf-8")),
        "train_hop_v2.py":
            make_trainer(trainer.read_text(encoding="utf-8")),
    }
    for name, source in output.items():
        compile(source, str(root / name), "exec")
    for name, source in output.items():
        path = root / name
        path.write_text(source, encoding="utf-8")
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
