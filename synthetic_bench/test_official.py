"""The authors' recipes (CPU): values against the official files, the schedules against the
official code, and a stopped run that continues exactly as if it had not been stopped.
Run: python -m synthetic_bench.test_official"""
import os
import re
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import torch
import yaml

from synthetic_bench import adapters, jobs as J, tasks as S, train as T
from synthetic_bench.configs import LONG, OFFICIAL

BASE = adapters.BASE


def test_values():
    for m, r in OFFICIAL.items():
        c, hp = r["cfg"], r["hp"]
        assert hp["patience"] > hp["max_epochs"] and hp["decay_all"]
        if m == "graphormer":
            with open(os.path.join(BASE, "Graphormer/examples/property_prediction/zinc.sh")) as f:
                text = f.read()
            o = lambda k: float(re.search(rf"--{k} ([0-9.e-]+)", text).group(1))
            assert (c["lr"], c["wd"], hp["batch_size"], hp["clip"], hp["end_lr"]) == (
                o("lr"), o("weight-decay"), o("batch-size"), o("clip-norm"), o("end-learning-rate"))
            assert hp["warmup"] == o("warmup-updates") / o("total-num-update")
            assert LONG["hp"]["total_steps"] == o("total-num-update") and LONG["cfg"] == c
            a = c["args"]
            assert (a["dropout"], a["attention_dropout"], a["act_dropout"]) == (
                o("dropout"), o("attention-dropout"), o("act-dropout"))
            assert a["multi_hop_max_dist"] == 20
            continue
        with open(os.path.join(BASE, c["repo"], c["yaml"])) as f:
            y = yaml.safe_load(f)
        q = y["optim"]
        assert (c["lr"], c["wd"], hp["batch_size"], hp["max_epochs"]) == (
            q["base_lr"], float(q["weight_decay"]), y["train"]["batch_size"], q["max_epoch"]), m
        assert (hp["clip"] is not None) == q.get("clip_grad_norm", False)
        if m == "gatedgcn":
            assert (hp["factor"], hp["plateau_patience"], hp["end_lr"]) == (
                q["reduce_factor"], q["schedule_patience"], float(q["min_lr"]))
            assert q["scheduler"] == "reduce_on_plateau" and hp["schedule"] == "plateau"
        else:
            assert q["scheduler"] == "cosine_with_warmup" and hp["schedule"] == "cosine"
            assert hp["warmup"] == q["num_warmup_epochs"] / q["max_epoch"]
        # the network itself is changed only as documented
        allowed = {"gnn.head", "dataset.edge_encoder", "dataset.edge_encoder_name",
                   "dataset.node_encoder", "dataset.node_encoder_name"}
        extra = {k for k in c["set"] if k not in allowed and not k.startswith("posenc_")}
        assert extra == ({"gnn.dim_inner"} if m == "gatedgcn" else set()), extra


def test_schedules():
    p = torch.nn.Parameter(torch.zeros(1))
    sys.path.insert(0, os.path.join(BASE, "fairseq"))
    from fairseq.optim.lr_scheduler.polynomial_decay_schedule import PolynomialDecayLRSchedule
    hp, total, lr = OFFICIAL["graphormer"]["hp"], 1000, 2e-4

    def ours(hp):
        opt = torch.optim.SGD([p], lr=lr)
        s, out = T.schedule(opt, hp, lr, total), []
        for _ in range(total):
            out.append(opt.param_groups[0]["lr"])
            opt.step()
            s.step()
        return out
    linear = ours(hp)
    class Fake:
        def set_lr(self, lr):
            self.lr = lr

        def get_lr(self):
            return self.lr
    f = PolynomialDecayLRSchedule.__new__(PolynomialDecayLRSchedule)
    f.optimizer, f.lr, f.end_learning_rate, f.total_num_update, f.power = (
        Fake(), lr, hp["end_lr"], total, 1.0)
    f.cfg = SimpleNamespace(warmup_updates=int(hp["warmup"] * total))
    off = [f.step_update(n) for n in range(total + 1)]
    warm = f.cfg.warmup_updates
    # Warm-up starts at 1/warm instead of 0; from its end on, the same number at each step.
    assert all(abs(a - b) < 1e-12 for a, b in zip(linear[:warm], off[1:]))
    assert all(abs(a - b) < 1e-12 for a, b in zip(linear[warm:], off[warm:]))
    assert max(linear) == lr and abs(off[-1] - 1e-9) < 1e-15
    # The shared loop's own schedule is what it always was.
    import math
    w = 50
    old = [lr * ((s + 1) / w if s < w else 0.5 * (1 + math.cos(math.pi * (s - w) / (total - w))))
           for s in range(total)]
    assert all(abs(a - b) < 1e-15 for a, b in zip(ours(dict(warmup=0.05)), old))


def one_model(m):
    """Parameters within the budget; a stopped and continued run ends like a whole one."""
    torch.set_num_threads(1)                                  # sums are then repeatable
    epochs = 3 if m == "grit" else 5                          # slow on a CPU
    r = OFFICIAL[m]
    ad = adapters.make(m, r["cfg"], S.DIM + 2, S.DIM)
    n = sum(p.numel() for p in ad.build().parameters())
    assert 300_000 <= n <= 500_000, n
    with tempfile.TemporaryDirectory() as d:
        os.environ["SB_CACHE"] = os.path.join(d, "cache")
        os.makedirs(os.path.join(d, "T3_k2"))
        for sp, k in (("train", 9), ("val", 4), ("test", 4)):
            S.save(os.path.join(d, "T3_k2", sp + ".npz"),
                   [S.make_graph("T3", 2, sp, i) for i in range(k)])
        hp = dict(r["hp"], batch_size=4, max_epochs=epochs)
        if m == "graphormer":
            hp.update(total_steps=14, milestones=[7, 14])         # 3 steps per epoch: 5 epochs
        if m == "gatedgcn":
            hp.update(plateau_patience=0)
        go = lambda ck, **k: T.run(m, "T3_k2", 1, d, r["cfg"], 9, 0, os.path.join(d, ck),
                                   device="cpu", **hp, **k)
        whole = go("a.pt")
        state, real, calls = os.path.join(d, "s.pt"), T.save_atomic, []

        def stop(obj, path):
            real(obj, path)
            calls.append(path)
            if path == state and len(obj["history"]) == epochs - 2:
                raise KeyboardInterrupt
        T.save_atomic = stop
        try:
            go("b.pt", resume=state, save_every=0)
            raise AssertionError("was not stopped")
        except KeyboardInterrupt:
            pass
        T.save_atomic = real
        again = go("b.pt", resume=state, save_every=10 ** 9)
        strip = lambda h: [{k: v for k, v in e.items() if not k.endswith("_s")} for e in h]
        assert len(whole["history"]) == epochs and strip(whole["history"]) == strip(again["history"])
        for k in ("test_acc", "test_loss", "val_acc", "best_epoch", "milestones", "steps"):
            assert whole[k] == again[k], (k, whole[k], again[k])
        a, b = (torch.load(os.path.join(d, x), weights_only=False)["state"] for x in ("a.pt", "b.pt"))
        assert all(torch.equal(a[k], b[k]) for k in a)
        if m == "graphormer":
            marks = whole["milestones"]
            assert [(x["milestone"], x["steps"]) for x in marks] == [(7, 6), (14, 12)], marks
            for x in marks:
                ck = torch.load(os.path.join(d, f"a.step{x['milestone']}.pt"), weights_only=False)
                best = max(whole["history"][:x["epoch"] + 1], key=lambda h: (h["val_acc"], -h["val_loss"]))
                assert ck["best_epoch"] == x["best_epoch"] == best["epoch"]
            # looking at the test set on the way changes nothing
            hp.pop("milestones")
            assert strip(go("c.pt")["history"]) == strip(whole["history"])
    print(f"PASS {m}: {n:,} parameters, continues exactly", flush=True)


def test_jobs():
    js = J.jobs("official")
    assert len(js) == len({j[0] for j in js}) == 16
    for name, _, args in js + J.jobs("official_long"):
        a = dict(zip(args[::2], args[1::2]))
        m, recipe, lv, n, s = J.parse(name)
        assert (a["--model"], a["--recipe"], a["--level"], a["--seed"]) == (m, recipe, lv, str(s))
        assert s == 1 and n is None
    (name, _, args), = J.jobs("envcheck")
    import json
    with open(os.path.join(J.runs_dir("final"), name + ".json")) as f:
        old = json.load(f)
    a = dict(zip(args[::2], args[1::2]))
    assert int(a["--config"]) == old["config"] and int(a["--patience"]) == old["hp"]["patience"]


if __name__ == "__main__":
    if len(sys.argv) > 1:
        one_model(sys.argv[1])
        sys.exit()
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("PASS", name, flush=True)
    procs = {m: subprocess.Popen([sys.executable, "-m", "synthetic_bench.test_official", m], text=True,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT) for m in OFFICIAL}
    bad = []
    for m, q in procs.items():
        lines = q.communicate()[0].splitlines()
        print("\n".join([l for l in lines if l.startswith("PASS")] if q.returncode == 0 else lines[-25:]))
        bad += [m] if q.returncode else []
    sys.exit(f"FAILED: {bad}" if bad else 0)
