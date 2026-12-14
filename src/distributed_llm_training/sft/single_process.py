"""Single-process fine-tuning step: the reference the data-parallel step must match.

From the author's generative-recsys repository (v0.1.0, `genrec.sft.loss` and `genrec.sft.train`), reduced to what a
training step needs.
"""

import torch
import torch.nn.functional as F

IGNORE_INDEX = -100


def causal_lm_loss(logits, labels, num_items_in_batch=None):
    """Next-token loss over trained tokens (label != -100).

    Without `num_items_in_batch`: the mean over this batch's trained tokens. With it: the sum divided by that
    count, so accumulated micro-batches add up to the full-batch mean.
    """
    logits = logits[:, :-1].reshape(-1, logits.shape[-1]).float()
    labels = labels[:, 1:].reshape(-1)
    if num_items_in_batch is None:
        return F.cross_entropy(logits, labels, ignore_index=IGNORE_INDEX, reduction="mean")
    loss_sum = F.cross_entropy(logits, labels, ignore_index=IGNORE_INDEX, reduction="sum")
    return loss_sum / num_items_in_batch


def collate(examples, pad_id, multiple_of=8):
    """Left-pad to the longest example, rounded up to `multiple_of`; labels are padded with -100."""
    longest = max(len(e["input_ids"]) for e in examples)
    width = -(-longest // multiple_of) * multiple_of
    out = {"input_ids": [], "attention_mask": [], "labels": []}
    for e in examples:
        pad = width - len(e["input_ids"])
        out["input_ids"].append([pad_id] * pad + e["input_ids"])
        out["attention_mask"].append([0] * pad + e["attention_mask"])
        out["labels"].append([IGNORE_INDEX] * pad + e["labels"])
    return {k: torch.tensor(v) for k, v in out.items()}


def epoch_groups(n_examples, micro_batch_size, grad_accum, seed, epoch):
    """Example indices of one epoch: optimizer steps -> micro-batches -> example indices."""
    generator = torch.Generator().manual_seed(seed + epoch)
    order = torch.randperm(n_examples, generator=generator).tolist()
    micro = [order[i : i + micro_batch_size] for i in range(0, n_examples, micro_batch_size)]
    return [micro[i : i + grad_accum] for i in range(0, len(micro), grad_accum)]


def lr_lambda(step, warmup, total):
    """LR multiplier: linear 0 -> 1 over `warmup` steps, then linear 1 -> 0 at `total`."""
    if step < warmup:
        return step / max(1, warmup)
    return max(0.0, (total - step) / max(1, total - warmup))


def train_step(model, batches, optimizer, scheduler, max_grad_norm=1.0):
    """One optimizer step over `batches` (the grad-accumulation micro-batches)."""
    model.train()
    n = int(sum((b["labels"][:, 1:] != IGNORE_INDEX).sum() for b in batches))
    total = 0.0
    for b in batches:
        logits = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits
        loss = causal_lm_loss(logits, b["labels"], n)
        loss.backward()
        total += loss.item()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    lr = scheduler.get_last_lr()[0]
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad()
    return {"loss": total, "grad_norm": float(grad_norm), "lr": lr}
