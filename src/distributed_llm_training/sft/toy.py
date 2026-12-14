"""A small fine-tuning problem for CPU checks: tiny Qwen2, synthetic prompt/target examples, AdamW."""

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from distributed_llm_training.data_parallel import DataParallelBucket
from distributed_llm_training.sft.single_process import IGNORE_INDEX, collate, epoch_groups, lr_lambda

VOCAB_SIZE = 256
PAD_ID = 0
BUCKET_CAP = 20_000  # elements per bucket: several buckets for this 90,688-parameter model
MICRO_BATCH_SIZE = 2
TOTAL_STEPS = 4
MAX_GRAD_NORM = 0.5  # below the real gradient norm, so clipping is active


def make_model(seed=0):
    """Tiny Qwen2 (tied embeddings). Same seed on every rank -> identical starting weights."""
    torch.manual_seed(seed)
    config = Qwen2Config(
        vocab_size=VOCAB_SIZE,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        tie_word_embeddings=True,
    )
    return Qwen2ForCausalLM(config)


def wrap(model):
    """Bucketed data parallelism around the model."""
    return DataParallelBucket(model, cap=BUCKET_CAP)


def make_examples(n, seed=1):
    """Synthetic SFT examples: prompt of 5-20 tokens (label -100), target of 1-12 trained tokens."""
    g = torch.Generator().manual_seed(seed)
    examples = []
    for _ in range(n):
        n_prompt = int(torch.randint(5, 21, (1,), generator=g))
        n_target = int(torch.randint(1, 13, (1,), generator=g))
        ids = torch.randint(1, VOCAB_SIZE, (n_prompt + n_target,), generator=g).tolist()
        labels = [IGNORE_INDEX] * n_prompt + ids[n_prompt:]
        examples.append({"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels})
    return examples


def make_steps(grad_accum, n_steps=TOTAL_STEPS):
    """Collated micro-batches for `n_steps` optimizer steps; every rank builds the same global list."""
    examples = make_examples(n_steps * grad_accum * MICRO_BATCH_SIZE)
    groups = epoch_groups(len(examples), MICRO_BATCH_SIZE, grad_accum, seed=42, epoch=0)
    return [[collate([examples[i] for i in mb], PAD_ID) for mb in group] for group in groups]


def make_optimizer(model):
    """AdamW + warmup/decay schedule, as in the genrec SFT loop."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: lr_lambda(s, warmup=1, total=TOTAL_STEPS + 1))
    return optimizer, scheduler


def flat_grads(model):
    return torch.cat([p.grad.flatten() for p in model.parameters()])


def flat_weights(model):
    return torch.cat([p.detach().flatten() for p in model.parameters()])
