"""Turn the --quick run into an estimate of the full run."""

import sys

from scripts.pattern_gate.common import read_json

run, det = read_json(sys.argv[1]), read_json(sys.argv[2])
budget = float(sys.argv[3])
bs = run["config"]["exp3"]["args"]["batch_size"]
full = {"train": -(-10000 // bs), "val": -(-2000 // bs)}
h, b = run["history"][-1], run["batches"]
epoch = sum(h[f"{s}_s"] / b[s] * full[s] for s in full)
detect = det["seconds"] / b["test"] * full["val"] / 3600
patience = run["config"]["exp3"]["args"]["patience"]
print(f"  physical GPU {run['physical_gpu']}: {run['sec_per_epoch']:.1f} s/epoch on the "
      f"quick subset -> about {epoch:.0f} s per full epoch")
first = 31 + patience
for label, n in (("shortest possible", first), ("100 epochs per seed", max(100, first))):
    hours = min(n * epoch / 3600, budget)
    print(f"  full run, {label} ({n} epochs): about {hours + 2 * detect:.1f} h wall time, "
          f"{2 * hours + 3 * detect:.1f} GPU-hours")
if first * epoch / 3600 > budget:
    print(f"  WARNING: training is capped at {budget:.2f} h per seed, which is about "
          f"{int(budget * 3600 / epoch)} epochs")
