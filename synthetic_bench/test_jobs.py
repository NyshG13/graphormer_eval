"""Queue test (CPU, seconds): fake jobs, two workers. python -m synthetic_bench.test_jobs"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import tempfile
import time


def patch(root):
    from synthetic_bench import jobs as J
    J.RESULTS, J.EXT = os.path.join(root, "res"), os.path.join(root, "ext")
    J.jobs = lambda stage: [(f"j{i}", "synthetic_bench.test_jobs",
                             ["--name", f"j{i}", "--root", root]) for i in range(6)]
    os.makedirs(J.logs_dir("pilot"), exist_ok=True)
    return J


def work(root, gpu, run_id):
    J = patch(root)
    J.worker(argparse.Namespace(stage="pilot", gpu=gpu, run_id=run_id, workers=0))


def workers(root, run_id):
    ps = [mp.Process(target=work, args=(root, g, run_id)) for g in ("1", "3")]
    [p.start() for p in ps]
    [p.join() for p in ps]


def main():
    with tempfile.TemporaryDirectory() as root:
        J = patch(root)
        starts = lambda: open(os.path.join(root, "starts")).read().split()
        done = lambda: sorted(os.listdir(J.runs_dir("pilot")))
        open(os.path.join(root, "break_j2"), "w").close()
        workers(root, "a")                                   # j2 fails, the rest finish
        assert sorted(starts()) == [f"j{i}" for i in range(6)], starts()
        assert done() == [f"j{i}.json" for i in (0, 1, 3, 4, 5)]
        os.remove(os.path.join(root, "break_j2"))
        workers(root, "b")                                   # only j2 runs again
        assert len(starts()) == 7 and starts()[-1] == "j2" and len(done()) == 6
        os.remove(os.path.join(J.runs_dir("pilot"), "j4.json"))
        p = mp.Process(target=work, args=(root, "1", "c"))   # killed in the middle of j4
        open(os.path.join(root, "slow"), "w").close()
        p.start()
        while len(starts()) < 8:
            time.sleep(0.1)
        p.kill()
        p.join()
        os.remove(os.path.join(root, "slow"))
        time.sleep(3)                                        # let the orphaned fake job end
        assert "j4.json" not in done()                       # the orphan's result is not used
        workers(root, "d")
        assert len(done()) == 6
        rows = [json.load(open(os.path.join(J.runs_dir("pilot"), f))) for f in done()]
        assert all(r["gpu"] in ("1", "3") and r["seen"] == r["gpu"] for r in rows)
        assert J.gpu_hours("pilot") > 0
    print("PASS test_jobs")


if __name__ == "__main__":
    if "--name" in sys.argv:                                 # this process is a fake job
        q = argparse.ArgumentParser()
        for k in ("--name", "--root", "--data", "--out"):
            q.add_argument(k)
        a = q.parse_args()
        with open(os.path.join(a.root, "starts"), "a") as f:
            f.write(a.name + "\n")
        time.sleep(2 if os.path.exists(os.path.join(a.root, "slow")) else 0.2)
        if os.path.exists(os.path.join(a.root, "break_" + a.name)):
            sys.exit(1)
        from synthetic_bench.train import write_json
        write_json(a.out, dict(test_acc=0.5, seen=os.environ["CUDA_VISIBLE_DEVICES"]))
    else:
        main()
