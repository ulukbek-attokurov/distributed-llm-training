"""Per-rank event timeline: when each all-reduce starts and ends, next to forward and backward.

Async all-reduces are timed with a callback on their future, which fires when the communication completes.
"""

import time

import torch.distributed as dist


class Timeline:
    def __init__(self):
        self.t0 = time.perf_counter()
        self.spans = []  # (lane, label, start_ms, end_ms)
        self._real_all_reduce = None

    def now(self):
        return (time.perf_counter() - self.t0) * 1e3

    def span(self, lane, label, start, end):
        self.spans.append((lane, label, start, end))

    def trace_all_reduce(self):
        """Wrap dist.all_reduce; the data-parallel classes call it through the module, so they are traced too."""
        real = self._real_all_reduce = dist.all_reduce

        def traced(tensor, *args, **kwargs):
            start = self.now()
            size = tensor.numel()
            work = real(tensor, *args, **kwargs)
            if kwargs.get("async_op"):
                work.get_future().then(lambda _: self.span("comm", f"{size}", start, self.now()))
            else:
                self.span("comm", f"{size}", start, self.now())
            return work

        dist.all_reduce = traced

    def untrace(self):
        if self._real_all_reduce is not None:
            dist.all_reduce = self._real_all_reduce
            self._real_all_reduce = None
