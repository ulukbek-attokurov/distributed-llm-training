"""A small regression problem and its single-process reference: what every data-parallel run must reproduce."""

import torch
import torch.distributed as dist
from torch import nn

GLOBAL_BATCH = 16  # samples per optimizer step, summed over all ranks
STEPS = 3
LR = 0.1


def make_model(seed=0):
    """MLP 8 -> 16 -> 16 -> 1 (433 parameters). Same seed on every rank -> identical starting weights."""
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 1))


def make_data(n=GLOBAL_BATCH, seed=1):
    """y = sum(x) + noise. Every rank builds the same global batch, then keeps its own shard."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 8, generator=g)
    y = x.sum(dim=1, keepdim=True) + 0.1 * torch.randn(n, 1, generator=g)
    return x, y


def shard(x, y, rank, world_size):
    """Rank r keeps rows [r * n, (r + 1) * n) of the global batch."""
    n = x.shape[0] // world_size
    return x[rank * n : (rank + 1) * n], y[rank * n : (rank + 1) * n]


def loss_fn(pred, y):
    return ((pred - y) ** 2).mean()


def reference_model(steps=STEPS, lr=LR):
    """ONE process, the FULL global batch, plain SGD."""
    model = make_model()
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    x, y = make_data()
    for _ in range(steps):
        opt.zero_grad()
        loss_fn(model(x), y).backward()
        opt.step()
    return model


def flat_weights(model):
    return torch.cat([p.detach().flatten() for p in model.parameters()])


def compare_with_reference(model, steps=STEPS):
    """Return (same weights on all ranks, max |w - w_ref| on this rank)."""
    flat = flat_weights(model)
    gathered = [torch.zeros_like(flat) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, flat)
    same = all(torch.equal(gathered[0], f) for f in gathered)
    diff = (flat - flat_weights(reference_model(steps))).abs().max().item()
    return same, diff


def train(dp_model, rank, world_size, grad_acc=1, steps=STEPS, lr=LR):
    """Data-parallel SGD on this rank's shard, with `grad_acc` micro-batches per optimizer step.

    Gradients are synchronized on the last micro-batch only (require_backward_grad_sync).
    """
    opt = torch.optim.SGD(dp_model.parameters(), lr=lr)
    x, y = shard(*make_data(), rank, world_size)
    for _ in range(steps):
        opt.zero_grad()
        for i, (xb, yb) in enumerate(zip(x.chunk(grad_acc), y.chunk(grad_acc), strict=True)):
            dp_model.require_backward_grad_sync = i == grad_acc - 1
            (loss_fn(dp_model(xb), yb) / grad_acc).backward()
        if hasattr(dp_model, "finish_gradient_synchronization"):
            dp_model.finish_gradient_synchronization()
        opt.step()
    return dp_model
