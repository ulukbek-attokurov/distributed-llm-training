"""Data-parallel fine-tuning against the single-process step, and the mistakes that break it.

Tiny Qwen2 on CPU, AdamW with gradient clipping. The number of micro-batches per step may not divide evenly by the
number of ranks, so the ranks train on different numbers of tokens.
usage: torchrun --nproc-per-node 2 -m distributed_llm_training.experiments.sft_check [--out FILE]
"""

import argparse

import torch
import torch.distributed as dist

from distributed_llm_training.distributed import gather_to_rank0, setup, write_json
from distributed_llm_training.sft import dp_train_step, shard_micro_batches, step
from distributed_llm_training.sft.single_process import IGNORE_INDEX, train_step
from distributed_llm_training.sft.toy import (
    MAX_GRAD_NORM,
    TOTAL_STEPS,
    flat_weights,
    make_model,
    make_optimizer,
    make_steps,
    wrap,
)

TOLERANCE = 1e-4


def local_token_count(batches):
    return int(sum((b["labels"][:, 1:] != IGNORE_INDEX).sum() for b in batches))


def step_mean_per_rank(model, batches, optimizer, scheduler, max_grad_norm):
    """Mistake: each rank divides by its own token count and the gradients are averaged."""
    original = step.count_trained_tokens
    step.count_trained_tokens = lambda b: local_token_count(b) * dist.get_world_size()
    try:
        return dp_train_step(model, batches, optimizer, scheduler, max_grad_norm)
    finally:
        step.count_trained_tokens = original


def step_unscaled_loss(model, batches, optimizer, scheduler, max_grad_norm):
    """Mistake: the global count is used, but the division by N inside the wrapper is not cancelled."""
    original = step.count_trained_tokens
    step.count_trained_tokens = lambda b: original(b) * dist.get_world_size()
    try:
        out = dp_train_step(model, batches, optimizer, scheduler, max_grad_norm)
    finally:
        step.count_trained_tokens = original
    return {**out, "loss": out["loss"] * dist.get_world_size()}


def step_clip_before_sync(model, batches, optimizer, scheduler, max_grad_norm):
    """Mistake: clip each rank's own gradient, then synchronize."""
    n_tokens = step.count_trained_tokens(batches)
    loss = step.accumulate_gradients(model, batches, n_tokens)
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    model.finish_gradient_synchronization()
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad()
    return {"loss": step.sum_over_ranks(loss), "grad_norm": float(grad_norm)}


VARIANTS = {
    "correct": dp_train_step,
    "mean per rank": step_mean_per_rank,
    "loss not scaled by N": step_unscaled_loss,
    "clip before sync": step_clip_before_sync,
}


def run(step_fn, micro_batches_per_step):
    """Train both versions; return the largest weight difference and relative gradient-norm error."""
    rank, world_size = dist.get_rank(), dist.get_world_size()
    reference, model = make_model(), wrap(make_model())
    reference_optimizer, optimizer = make_optimizer(reference), make_optimizer(model)
    norm_error = 0.0
    for batches in make_steps(micro_batches_per_step)[:TOTAL_STEPS]:
        expected = train_step(reference, batches, *reference_optimizer, MAX_GRAD_NORM)
        got = step_fn(model, shard_micro_batches(batches, rank, world_size), *optimizer, MAX_GRAD_NORM)
        norm_error = max(norm_error, abs(got["grad_norm"] / expected["grad_norm"] - 1))
    weight_diff = (flat_weights(model) - flat_weights(reference)).abs().max().item()
    return weight_diff, norm_error


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--micro-batches", type=int, nargs="+", default=[4, 5, 6])
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS))
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    rank, world_size = setup()
    runs = []
    for name in args.variants:
        for n in args.micro_batches:
            results = gather_to_rank0(run(VARIANTS[name], n))
            if rank == 0:
                weight_diff = max(r[0] for r in results)
                norm_error = max(r[1] for r in results)
                ok = weight_diff < TOLERANCE / 10 and norm_error < TOLERANCE
                runs.append(
                    {
                        "variant": name,
                        "micro_batches": n,
                        "max_abs_weight_diff": weight_diff,
                        "max_rel_grad_norm_error": norm_error,
                        "ok": ok,
                    }
                )
                print(
                    f"rank 0 {name}, {n} micro-batches: max|w - w_ref| {weight_diff:.1e}, "
                    f"grad norm error {norm_error:.1e} {'OK' if ok else 'MISMATCH'}",
                    flush=True,
                )
    if rank == 0 and args.out:
        write_json(args.out, {"world_size": world_size, "steps": TOTAL_STEPS, "runs": runs})
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
