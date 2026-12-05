"""Every data-parallel variant against the single-process reference (3 SGD steps, global batch 16).

usage: torchrun --nproc-per-node N -m distributed_llm_training.experiments.correctness [--out DIR]
"""

import argparse
import sys

import torch.distributed as dist

from distributed_llm_training.data_parallel import (
    DataParallelBucket,
    DataParallelNaive,
    DataParallelOverlap,
    DataParallelOverlapAuto,
)
from distributed_llm_training.distributed import print_all, setup, write_json
from distributed_llm_training.experiments.pitfalls import HookOnGradient, ReducesHookArgument
from distributed_llm_training.toy import compare_with_reference, make_model, train

TOL = 1e-5
VARIANTS = {
    "naive": DataParallelNaive,
    "overlap": DataParallelOverlap,
    "overlap_auto": DataParallelOverlapAuto,
    "bucket_cap1": lambda m: DataParallelBucket(m, cap=1),  # one parameter per bucket
    "bucket_cap200": lambda m: DataParallelBucket(m, cap=200),  # 3 buckets: 33 | 256 | 144 elements
    "bucket_cap433": lambda m: DataParallelBucket(m, cap=433),  # the whole model in one bucket
    "pitfall_hook_on_gradient": HookOnGradient,
    "pitfall_reduces_hook_argument": ReducesHookArgument,
}


def run(names, grad_accs):
    rank, world_size = setup()
    rows = []
    for name in names:
        for grad_acc in grad_accs:
            model = train(VARIANTS[name](make_model()), rank, world_size, grad_acc)
            same, diff = compare_with_reference(model.module)
            diffs = [None] * world_size
            dist.all_gather_object(diffs, diff)
            worst = max(diffs)
            ok = same and worst < TOL
            rows.append(
                {"variant": name, "grad_acc": grad_acc, "same_on_all_ranks": same, "max_abs_diff": worst, "ok": ok}
            )
            print_all(
                f"rank {rank}: {name} grad_acc={grad_acc} max|w - w_ref|={diff:.1e} -> {'OK' if ok else 'MISMATCH'}"
            )
    return rank, world_size, rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/data_parallel")
    parser.add_argument("--variants", nargs="*", default=list(VARIANTS))
    parser.add_argument("--grad-acc", nargs="*", type=int, default=[1, 2])
    args = parser.parse_args()
    rank, world_size, rows = run(args.variants, args.grad_acc)
    if rank == 0 and args.out != "-":
        write_json(
            f"{args.out}/correctness_{world_size}ranks.json", {"world_size": world_size, "tolerance": TOL, "runs": rows}
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    sys.exit(main())
