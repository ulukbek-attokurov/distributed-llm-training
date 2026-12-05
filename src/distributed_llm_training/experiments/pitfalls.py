"""Two plausible-looking data-parallel hooks that train silently wrong (re-implemented to reproduce the bugs)."""

import torch.distributed as dist
from torch import nn


class HookOnGradient(nn.Module):
    """Pitfall 1: `register_hook` on each parameter, reducing the gradient it receives.

    That hook fires BEFORE autograd adds the gradient into p.grad and sees only the current micro-batch. With
    gradient accumulation the earlier micro-batches (sync off) stay local: p.grad = local g_0 + average of g_1.
    Correct without gradient accumulation.
    """

    def __init__(self, module):
        super().__init__()
        self.module = module
        self.require_backward_grad_sync = True
        for p in self.module.parameters():
            p.register_hook(self._allreduce)

    def forward(self, *inputs, **kwargs):
        return self.module(*inputs, **kwargs)

    def _allreduce(self, grad):
        if self.require_backward_grad_sync:
            dist.all_reduce(grad)
            grad /= dist.get_world_size()
        return grad


class ReducesHookArgument(HookOnGradient):
    """Pitfall 2: same body, but registered with `register_post_accumulate_grad_hook`.

    That hook receives the PARAMETER, not the gradient, so the body averages the weights (identical on all ranks:
    a no-op) and the gradients are never synchronized. Wrong even without gradient accumulation.
    """

    def __init__(self, module):
        nn.Module.__init__(self)
        self.module = module
        self.require_backward_grad_sync = True
        for p in self.module.parameters():
            p.register_post_accumulate_grad_hook(self._allreduce)
