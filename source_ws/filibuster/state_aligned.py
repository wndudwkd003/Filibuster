"""Attention-output state alignment and streaming Meta-LoRA for a frozen backbone."""

from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F

from .generative_adapter import applied_low_rank, capture, decoder_blocks, encode_backbone


class AttentionMemory(nn.Module):
    def __init__(self, feature_dim, input_dim, output_dim, slots, rank, retention_temperature):
        super().__init__()
        self.key = nn.Linear(feature_dim, rank, bias=False)
        self.value = nn.Linear(feature_dim, rank, bias=False)
        self.queries = nn.Parameter(torch.randn(slots, rank) / rank**.5)
        self.decay = nn.Linear(rank, rank)
        self.down = nn.Linear(input_dim, rank, bias=False)
        self.readout = nn.Parameter(torch.randn(slots, output_dim) * 0.001)
        self.retention_temperature = retention_temperature

    def compress(self, features, previous=None, attention_mask=None):
        features = features.to(self.queries)
        key = self.key(features)
        value = self.value(features)
        mask = attention_mask[:, None, :].bool() if attention_mask is not None else None
        local = F.scaled_dot_product_attention(self.queries.expand(features.shape[0], -1, -1), key, value, attn_mask=mask)
        if previous is None:
            return local
        decay = self.decay(local).sigmoid().pow(1 / self.retention_temperature)
        return decay * previous.to(local) + local

    def factors(self, memory):
        return self.down.weight.T, memory.transpose(-1, -2) @ self.readout


class StateAlignedAdapter(nn.Module):
    def __init__(self, model, rank=8, layers=None, slots=16, scale=1.0, retention_temperature=1.0):
        super().__init__()
        object.__setattr__(self, "backbone", model)
        model.requires_grad_(False).eval()
        self.blocks = decoder_blocks(model, layers)
        self.attention = {key: block.self_attn for key, block in self.blocks.items()}
        self.projections = {key: attn.o_proj for key, attn in self.attention.items()}
        self.memory = nn.ModuleDict({
            key: AttentionMemory(layer.out_features, layer.in_features, layer.out_features, slots, rank, retention_temperature)
            for key, layer in self.projections.items()
        })
        self.scale = scale
        self.to(device=next(model.parameters()).device)

    @contextmanager
    def applied(self, state):
        factors = {key: self.memory[key].factors(value) for key, value in (state or {}).items()}
        with applied_low_rank(self.projections, factors, scale=self.scale):
            yield

    def encode(self, input_ids, previous=None, *, attention_mask=None, differentiable=False):
        with torch.no_grad(), self.applied(previous), capture(self.attention) as features:
            encode_backbone(self.backbone, input_ids, attention_mask)
        with torch.set_grad_enabled(differentiable and torch.is_grad_enabled()):
            return {key: self.memory[key].compress(features[key], (previous or {}).get(key), attention_mask)
                    for key in self.memory}


def alignment_loss(adapter, history, query, target, *, chunk_size, window, task_alignment=False):
    backbone = adapter.backbone
    available = max(0, history.shape[1] - window)
    evicted, recent = history[:, :available], history[:, available:]
    state = None
    for chunk in evicted.split(chunk_size, dim=1):
        if chunk.shape[1]:
            state = adapter.encode(chunk, state, differentiable=True)
    shared_length = query.shape[1] + target.shape[1]
    teacher_ids = torch.cat((history, query, target), dim=1)
    student_ids = torch.cat((recent, query, target), dim=1)
    with torch.no_grad(), capture(adapter.blocks) as teacher_states:
        teacher = backbone(input_ids=teacher_ids, use_cache=False).logits[:, -shared_length:-1].float()
    with adapter.applied(state), capture(adapter.blocks) as student_states:
        student_logits = backbone(input_ids=student_ids, use_cache=False).logits
    student = student_logits[:, -shared_length:-1].float()
    mse = torch.stack([
        F.mse_loss(student_states[key][:, -shared_length:].float(), teacher_states[key][:, -shared_length:].float())
        for key in adapter.blocks
    ]).mean()
    kl = F.kl_div(F.log_softmax(student, dim=-1), F.softmax(teacher, dim=-1), reduction="sum") / (student.shape[0] * student.shape[1])
    predictions = student_logits[:, -(target.shape[1] + 1):-1].float()
    lm = F.cross_entropy(predictions.flatten(0, 1), target.flatten())
    objective = lm if task_alignment else kl
    return {"loss": objective + mse, "kl": kl, "state_mse": mse, "next_token": lm}
