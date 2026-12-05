# Changelog

## v0.1.0 — data parallelism from scratch

- Data-parallel wrappers built on `torch.distributed` hooks: blocking all-reduce per gradient, asynchronous
  all-reduce overlapped with backward (explicit wait, or automatic at the end of backward), and gradient buckets
  (one asynchronous all-reduce per flat buffer).
- Gradient accumulation with synchronization on the last micro-batch only.
- Checks against single-process training at 2 and 4 ranks, with and without gradient accumulation; two hook pitfalls
  reproduced and detected.
- Experiments: cost of one all-reduce call, step time per variant on two model shapes, per-rank timelines.
