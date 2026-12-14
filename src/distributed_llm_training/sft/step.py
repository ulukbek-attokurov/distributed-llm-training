"""Data-parallel SFT step: the same update as `single_process.train_step`, computed by N ranks.

`model` is a DataParallelBucket: during backward it all-reduces the gradients (SUM), and
`finish_gradient_synchronization()` divides them by N.
"""

import torch
import torch.distributed as dist

from distributed_llm_training.sft.single_process import IGNORE_INDEX, causal_lm_loss


def shard_micro_batches(micro_batches, rank, world_size):
    """The micro-batches of one optimizer step that this rank trains on, dealt round-robin.

    Every rank needs at least one: a rank without a backward never joins the all-reduce and the others hang.
    Raise ValueError if there are fewer micro-batches than ranks.
    """
    if len(micro_batches) < world_size:
        raise ValueError(f"{len(micro_batches)} micro-batches for {world_size} ranks: every rank needs at least one")
    return micro_batches[rank::world_size]


def count_trained_tokens(batches):
    """Number of trained tokens (shifted label != -100) in `batches`, summed over ALL ranks."""
    n = sum((b["labels"][:, 1:] != IGNORE_INDEX).sum() for b in batches)
    dist.all_reduce(n, dist.ReduceOp.SUM)
    return int(n.item())


def accumulate_gradients(model, batches, n_tokens):
    """Forward + backward over this rank's micro-batches; sync only on the last one.

    Return this rank's part of the global loss, as a float.
    """
    total = 0.0
    for i, b in enumerate(batches):
        model.require_backward_grad_sync = i == len(batches) - 1
        logits = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits
        loss = causal_lm_loss(logits, b["labels"], n_tokens)
        (loss * dist.get_world_size()).backward()
        total += loss.item()
    return total


def dp_train_step(model, batches, optimizer, scheduler, max_grad_norm=1.0):
    """One optimizer step over this rank's `batches`, in the right order.

    Return {"loss": global loss, "grad_norm": norm before clipping, "lr": lr used}.
    """
    model.train()
    n_tokens = count_trained_tokens(batches)
    loss = accumulate_gradients(model, batches, n_tokens)
    model.finish_gradient_synchronization()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    lr = scheduler.get_last_lr()[0]
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad()
    return {"loss": sum_over_ranks(loss), "grad_norm": float(grad_norm), "lr": lr}


def sum_over_ranks(value):
    """Sum a Python float over all ranks (each rank holds only its part of the loss)."""
    device = "cuda" if dist.get_backend() == "nccl" else "cpu"  # NCCL only sends GPU tensors
    t = torch.tensor(value, dtype=torch.float64, device=device)
    dist.all_reduce(t)
    return t.item()
