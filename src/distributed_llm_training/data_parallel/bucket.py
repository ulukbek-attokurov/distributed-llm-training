"""Gradient bucketing: one async all-reduce per bucket of gradients instead of one per parameter."""

import torch
import torch.distributed as dist
from torch import nn


def assign_buckets(params, cap):
    """Group params into buckets of at most `cap` elements, in the order their grads get ready.

    Walk params in REVERSE (last layer first). Start a new bucket when the next param would not fit.
    A param larger than cap gets its own bucket. Return a list of lists of params.
    """
    groups, size = [], 0
    for p in reversed(params):
        if not groups or (p.numel() + size) > cap:
            groups.append([])
            size = 0
        groups[-1].append(p)
        size += p.numel()
    return groups


class Bucket:
    """One flat buffer holding the gradients of several params, reduced with a single all-reduce."""

    def __init__(self, params):
        """One flat buffer per bucket; every param gets a view (a window with its shape) into it."""
        self.params = params
        self.n_ready = 0  # how many params have copied their grad in, this backward
        self.work = None  # handle of the in-flight all-reduce
        self.views = {}  # param -> view into self.flat, with the param's shape
        # same device and dtype as the gradients: NCCL cannot send CPU tensors, and bf16 halves the traffic
        self.flat = torch.zeros(sum(p.numel() for p in params), dtype=params[0].dtype, device=params[0].device)
        start = 0
        for p in params:
            self.views[p] = self.flat[start : start + p.numel()].view(p.shape)
            start += p.numel()

    def mark_ready(self, param):
        """Copy param.grad into its view; when the LAST param of the bucket arrives, launch ONE async SUM."""
        self.views[param].copy_(param.grad)
        self.n_ready += 1
        if self.n_ready == len(self.params):
            self.work = dist.all_reduce(self.flat, op=dist.ReduceOp.SUM, async_op=True)

    def finish(self):
        """Wait, average the buffer, copy the views back to param.grad, reset for the next step."""
        self.work.wait()
        self.flat /= dist.get_world_size()
        for p in self.params:
            p.grad.copy_(self.views[p])
        self.n_ready = 0
        self.work = None


class DataParallelBucket(nn.Module):
    """Overlap with fewer, larger messages: gradients are packed into buckets, one async all-reduce per bucket.

    `cap` is the bucket size in elements. Call finish_gradient_synchronization() before optimizer.step().
    """

    def __init__(self, module, cap):
        super().__init__()
        self.module = module
        self.require_backward_grad_sync = True
        params = [p for p in module.parameters() if p.requires_grad]
        self.buckets = [Bucket(group) for group in assign_buckets(params, cap)]
        self.bucket_of = {p: b for b in self.buckets for p in b.params}
        for p in params:
            p.register_post_accumulate_grad_hook(self._on_grad_ready)

    def forward(self, *inputs, **kwargs):
        return self.module(*inputs, **kwargs)

    def _on_grad_ready(self, param):
        if self.require_backward_grad_sync:
            self.bucket_of[param].mark_ready(param)

    def finish_gradient_synchronization(self):
        for bucket in self.buckets:
            bucket.finish()
