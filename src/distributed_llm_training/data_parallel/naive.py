"""Baseline: a blocking all-reduce of each gradient, inside backward, as soon as it is accumulated."""

import torch.distributed as dist
from torch import nn


class DataParallelNaive(nn.Module):
    """Average each gradient over ranks with a BLOCKING all-reduce from a post-accumulate hook.

    Correct, but backward stops at every parameter until its all-reduce is done: compute and communication run
    one after the other.
    """

    def __init__(self, module):
        super().__init__()
        self.module = module
        self.require_backward_grad_sync = True  # False on all but the last micro-batch of gradient accumulation
        for p in self.module.parameters():
            if p.requires_grad:
                # post-accumulate: fires after this backward's gradient was ADDED to p.grad, and receives the
                # parameter, so it must reduce p.grad (not its argument)
                p.register_post_accumulate_grad_hook(self._allreduce_grad)

    def forward(self, *inputs, **kwargs):
        return self.module(*inputs, **kwargs)

    def _allreduce_grad(self, param):
        if self.require_backward_grad_sync:
            dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
            param.grad /= dist.get_world_size()
