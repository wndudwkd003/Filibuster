"""Streaming bilinear adapter generator for a frozen Transformers backbone.

The Phi port follows the ICLR 2025 Generative Adapter design for attention
output projections, including a projected cross-moment and truncated SVD.
Its projection sizes and training data are experiment settings.
"""

from collections.abc import Mapping
from contextlib import ExitStack, contextmanager
from weakref import ref

import torch
from torch import Tensor, nn


MemoryState = dict[str, Tensor]
LowRank = tuple[Tensor, Tensor]


def decoder_blocks(model: nn.Module, layers=None) -> dict[str, nn.Module]:
    """Find the text decoder's attention blocks by their numerical depth."""
    paths = ("model.layers", "model.language_model.layers", "language_model.model.layers", "layers")
    modules = dict(model.named_modules())
    decoder = next((modules[name] for name in paths if name in modules), None)
    if decoder is None:
        raise ValueError("The backbone has no supported text decoder layer list.")
    available = {depth: block for depth, block in enumerate(decoder)
                 if hasattr(getattr(block, "self_attn", None), "o_proj")}
    chosen = list(available) if layers is None else layers
    if not chosen or any(depth not in available for depth in chosen):
        raise ValueError("Select decoder layers that expose self_attn.o_proj.")
    return {str(depth): available[depth] for depth in chosen}


def encode_backbone(model: nn.Module, input_ids: Tensor, attention_mask: Tensor | None = None):
    """Run the frozen text encoder without materializing vocabulary logits."""
    modules = dict(model.named_modules())
    paths = ("model.layers", "model.language_model.layers", "language_model.model.layers")
    encoder = next((modules[path.rsplit(".", 1)[0]] for path in paths if path in modules), model)
    return encoder(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)


@contextmanager
def capture(modules: Mapping[str, nn.Module], *, inputs=False):
    """Capture module inputs or the leading tensor of each module output."""
    result = {}

    def before(_module, args, kwargs, key):
        result[key] = args[0] if args else kwargs["hidden_states"]

    def after(_module, _args, output, key):
        result[key] = output[0] if isinstance(output, tuple) else output

    with ExitStack() as hooks:
        for key, module in modules.items():
            if inputs:
                handle = module.register_forward_pre_hook(
                    lambda m, args, kwargs, key=key: before(m, args, kwargs, key), with_kwargs=True,
                )
            else:
                handle = module.register_forward_hook(lambda m, args, output, key=key: after(m, args, output, key))
            hooks.callback(handle.remove)
        yield result


@contextmanager
def applied_low_rank(projections: Mapping[str, nn.Module], factors: Mapping[str, LowRank], *, scale=1.0):
    """Add x @ down @ up using per-layer [in,r] and [r,out] factors."""
    def apply(_module, args, kwargs, output, down, up):
        inputs = args[0] if args else kwargs["input"]
        down, up = down.to(inputs), up.to(inputs)
        return output + (inputs @ down @ up).to(output.dtype) * scale

    with ExitStack() as hooks:
        for key, (down, up) in factors.items():
            handle = projections[key].register_forward_hook(
                lambda m, args, kwargs, output, down=down, up=up: apply(m, args, kwargs, output, down, up),
                with_kwargs=True,
            )
            hooks.callback(handle.remove)
        yield


class BilinearProjection(nn.Module):
    def __init__(self, feature_size, input_size, output_size, memory_dim, rank):
        super().__init__()
        self.rank = rank
        self.a1 = nn.Parameter(torch.empty(output_size, memory_dim))
        self.a2 = nn.Parameter(torch.empty(memory_dim, feature_size))
        self.b1 = nn.Parameter(torch.empty(feature_size, memory_dim))
        self.b2 = nn.Parameter(torch.empty(memory_dim, input_size))
        for parameter in self.parameters():
            nn.init.xavier_uniform_(parameter)

    def statistics(self, features, mask=None):
        features = features.to(self.a2)
        left = features @ self.a2.T
        right = features @ self.b1
        if mask is not None:
            right = right * mask.unsqueeze(-1).to(right)
        return left.transpose(-2, -1) @ right

    def factors(self, state) -> LowRank:
        # The projection is small. Stabilize the SVD of rank-deficient
        # states in float64 and omit singular modes created by the offset.
        state = state.to(self.a2.device, dtype=torch.float64)
        size = state.shape[-1]
        diagonal = torch.linspace(1.0 / size, 1.0, size, dtype=state.dtype, device=state.device).diag()
        scale = state.detach().square().sum(dim=(-2, -1), keepdim=True).sqrt().clamp_min(1e-12) * 1e-6
        u, singular, vh = torch.linalg.svd(state + scale * diagonal, full_matrices=False)
        significant = singular[..., :self.rank] > 2 * scale.squeeze(-1)
        basis_v = vh[..., :self.rank, :].transpose(-2, -1).to(self.b2)
        basis_u = u[..., :, :self.rank].transpose(-2, -1).to(self.a1)
        return (self.b2.T @ basis_v) * significant.unsqueeze(-2), basis_u @ self.a1.T


class GenerativeAdapter(nn.Module):
    def __init__(self, model: nn.Module, memory_dim=32, rank=8, layers=None, scale=0.0625):
        super().__init__()
        if not 0 < rank <= memory_dim:
            raise ValueError("The generated adapter rank must be between 1 and the memory dimension.")
        self._backbone = ref(model)
        self.blocks = decoder_blocks(model, layers)
        self.projections = {key: block.self_attn.o_proj for key, block in self.blocks.items()}
        self.scale = scale
        self.mapping = nn.ModuleDict({
            key: BilinearProjection(projection.out_features, projection.in_features, projection.out_features,
                                    memory_dim, rank).to(projection.weight.device)
            for key, projection in self.projections.items()
        })
        model.requires_grad_(False)

    @contextmanager
    def applied(self, state: Mapping[str, Tensor] | None):
        factors = {key: self.mapping[key].factors(value) for key, value in (state or {}).items()}
        with applied_low_rank(self.projections, factors, scale=self.scale):
            yield

    def encode(self, input_ids: Tensor, previous: Mapping[str, Tensor] | None = None, *,
               attention_mask: Tensor | None = None, differentiable=False) -> MemoryState:
        """Summarize one chunk under the previous adapter and add its moments."""
        with self.applied(previous), capture(self.blocks, inputs=True) as features:
            with torch.set_grad_enabled(differentiable and torch.is_grad_enabled()):
                encode_backbone(self._backbone(), input_ids, attention_mask)
        state = {key: self.mapping[key].statistics(feature, attention_mask) for key, feature in features.items()}
        return {key: state[key] + previous[key].to(state[key]) if previous and key in previous else state[key]
                for key in self.mapping}

    def loss(self, prefix_ids: Tensor, context_ids: Tensor, continuation_ids: Tensor, chunk_size: int) -> Tensor:
        """Train on reconstruction plus continuation likelihood for an offline document."""
        state = None
        for chunk in context_ids.split(chunk_size, dim=-1):
            state = self.encode(chunk, state, differentiable=state is not None)
        model = self._backbone()
        with self.applied(state):
            reconstruction = language_loss(model, prefix_ids, context_ids)
            completion = language_loss(model, prefix_ids, continuation_ids)
        return reconstruction + completion


def language_loss(model, prefix, target):
    input_ids = torch.cat((prefix, target), dim=-1)
    labels = torch.cat((torch.full_like(prefix, -100), target), dim=-1)
    return model(input_ids=input_ids, labels=labels, use_cache=False).loss
