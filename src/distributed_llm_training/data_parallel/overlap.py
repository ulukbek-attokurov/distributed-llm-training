"""Overlap gradient communication with the rest of backward (async all-reduce launched from hooks)."""

import torch
import torch.distributed as dist
from torch import nn


class DataParallelOverlap(nn.Module):
    """Launch each gradient's all-reduce as soon as that gradient is ready, without waiting,
    so it overlaps with the backward of earlier layers. Wait once, before optimizer.step()."""

    def __init__(self, module):
        super().__init__()
        self.module = module
        self.require_backward_grad_sync = True
        self._pending = []  # (param, async Work handle), filled during backward
        for p in self.module.parameters():
            if p.requires_grad:
                p.register_post_accumulate_grad_hook(self._launch_allreduce)

    def forward(self, *inputs, **kwargs):
        return self.module(*inputs, **kwargs)

    def _launch_allreduce(self, param):
        """Hook, called by autograd once per parameter during backward: launch an async SUM, do not wait."""
        if self.require_backward_grad_sync:
            work = dist.all_reduce(param.grad, op=dist.ReduceOp.SUM, async_op=True)
            self._pending.append((param, work))

    def finish_gradient_synchronization(self):
        """Call after backward, before optimizer.step(): wait for every pending all-reduce, SUM -> average."""
        for param, work in self._pending:
            work.wait()
            param.grad /= dist.get_world_size()
        self._pending = []


class DataParallelOverlapAuto(DataParallelOverlap):
    """Same, but the wait runs automatically when backward ends (a callback queued on the autograd engine)."""

    def __init__(self, module):
        super().__init__(module)
        self._callback_queued = False

    def _launch_allreduce(self, param):
        super()._launch_allreduce(param)
        if self.require_backward_grad_sync and not self._callback_queued:
            torch.autograd.Variable._execution_engine.queue_callback(self._on_backward_end)
            self._callback_queued = True

    def _on_backward_end(self):
        self.finish_gradient_synchronization()
        self._callback_queued = False
