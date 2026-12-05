"""What the bucket buffer costs without any communication: copy gradients in, average, copy back.

Single process, one thread, the 134 MB of gradients of the wide model (8 x Linear(2048, 2048) weights).
usage: python -m distributed_llm_training.experiments.copy_cost [--out FILE]
"""

import argparse
import statistics
import time

import torch

from distributed_llm_training.distributed import write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=23)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--out", default="results/data_parallel/copy_cost.json")
    args = parser.parse_args()
    torch.set_num_threads(1)
    n = 2048 * 2048
    grads = [torch.randn(2048, 2048) for _ in range(8)]
    flat = torch.zeros(8 * n)
    views = [flat[i * n : (i + 1) * n].view(2048, 2048) for i in range(8)]
    times = []
    for _ in range(args.rounds):
        t = time.perf_counter()
        for v, g in zip(views, grads, strict=True):
            v.copy_(g)
        flat /= 2
        for v, g in zip(views, grads, strict=True):
            g.copy_(v)
        times.append((time.perf_counter() - t) * 1e3)
    kept = times[args.warmup :]
    row = {"median_ms": statistics.median(kept), "min_ms": min(kept), "max_ms": max(kept)}
    print(f"copy in + average + copy back, 134 MB: median {row['median_ms']:.1f} ms")
    write_json(args.out, {"bytes": 8 * n * 4, "threads": 1, "rounds_kept": len(kept), **row})


if __name__ == "__main__":
    main()
