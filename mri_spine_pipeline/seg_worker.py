"""Subprocess entry point: one TotalSegmentator task with determinism pinned."""
import argparse
import os
import random
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--fast", action="store_true")
    a = ap.parse_args()
    if os.environ.get("PYTHONHASHSEED") != "0":
        sys.exit("PYTHONHASHSEED must be 0 (set by the parent runner)")
    import numpy as np
    import torch
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(a.threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    from totalsegmentator.python_api import totalsegmentator
    kw = dict(ml=True, task=a.task, device=a.device, quiet=True, nr_thr_resamp=1, nr_thr_saving=1)
    if a.fast:
        kw["fast"] = True
    totalsegmentator(a.input, a.output, **kw)


if __name__ == "__main__":
    main()
