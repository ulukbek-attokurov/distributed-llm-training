# Changelog

## v0.2.0 — ring all-reduce, and fine-tuning an LLM on 2 GPUs

- Ring all-reduce from point-to-point messages (reduce-scatter, then all-gather), equal to `dist.all_reduce` on 2, 3
  and 4 ranks; timings against message size.
- Data-parallel fine-tuning step: global token count, loss scaling, one synchronization per optimizer step, clipping
  after synchronization. Checked against the single-process step; three common mistakes reproduced and detected.
- Qwen2.5-0.5B fine-tuned on 1 and on 2 RTX 4090: 1.92× faster per epoch and in total, same test metrics within noise.
- `DataParallelBucket` allocates its buffers on the device and in the dtype of the gradients, so it runs on GPUs (NCCL).
- Fixed an occasional crash when CPU experiments exit: gloo's threads were still running at interpreter shutdown.

## v0.1.0 — data parallelism from scratch

- Data-parallel wrappers built on `torch.distributed` hooks: blocking all-reduce per gradient, asynchronous
  all-reduce overlapped with backward (explicit wait, or automatic at the end of backward), and gradient buckets
  (one asynchronous all-reduce per flat buffer).
- Gradient accumulation with synchronization on the last micro-batch only.
- Checks against single-process training at 2 and 4 ranks, with and without gradient accumulation; two hook pitfalls
  reproduced and detected.
- Experiments: cost of one all-reduce call, step time per variant on two model shapes, per-rank timelines.
