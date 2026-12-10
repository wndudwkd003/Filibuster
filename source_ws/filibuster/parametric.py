"""Streaming generated-adapter updates interleaved with normal debate."""

from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from .adaptation import raw_training_target, selective_training_target, source_exposure
from .memory_training import load_mapper, save_weights
from .schema import stable_id


class GeneratedMemory:
    def __init__(self, backend, path, settings, model_alias, model, runtime):
        import torch
        from safetensors.torch import load_file

        self.torch = torch
        self.load_file = load_file
        self.backend = backend
        self.path = path
        self.settings = settings
        self.mapper = load_mapper(Path(settings["weights"]), settings["method"], backend, model_alias, model, runtime, settings)

    def state(self, previous):
        return self.load_file(self.path / previous["checkpoint"]) if previous else None

    def generate(self, keys, requests, states, phase):
        outputs = []
        for (item, agent), request in zip(keys, requests, strict=True):
            state = self.state(states[item].get(str(agent)))
            with self.torch.no_grad(), self.mapper.applied(state):
                outputs.extend(self.backend.generate([request], phase=phase, use_cache=False))
        return outputs

    def update(self, sample, agent, history, previous, step):
        interval = self.settings.get("update_interval", 4)
        if step == 0 or step % interval:
            return previous, None
        learned = previous.get("learned", []) if previous else []
        tokenizer = self.backend.backend.tokenizer
        limit = self.settings.get("train_tokens", 256)
        recent_rounds = interval + int(step == interval)
        claims = []
        started = perf_counter()
        if self.settings.get("training_data", "raw") == "raw":
            tokens, turn_ids = raw_training_target(tokenizer, history, recent_rounds, limit)
        else:
            tokens, claims = selective_training_target(tokenizer, sample, agent, history, recent_rounds, limit,
                                                       self.settings.get("max_claims", 8), learned)
            turn_ids = list(dict.fromkeys(claim.turn_id for claim in claims))
        exposure = source_exposure(history, recent_rounds, limit)
        if not tokens:
            return previous, {"agent": agent, "steps": 0, "examples": 0, "target_tokens": 0, **exposure,
                              "update_seconds": perf_counter() - started}
        state = self.state(previous)
        device = self.backend.backend.model.device
        ids = self.torch.tensor([tokens], device=device)
        with self.torch.no_grad():
            state = self.mapper.encode(ids, state)
        relative = Path("adapters") / stable_id(sample.id)[:16] / f"r{step}-agent{agent}.safetensors"
        destination = save_weights(self.path / relative, state)
        elapsed = perf_counter() - started
        claim_ids = {claim.id for claim in claims}
        return {"checkpoint": str(relative), "learned": sorted(set(learned) | claim_ids)}, {
            "agent": agent, "steps": 0, "memory_updates": 1, "examples": len(claims) or len(turn_ids),
            "target_tokens": len(tokens), **exposure, "source_ids": sorted({key for claim in claims for key in claim.source_ids}),
            "turn_ids": turn_ids, "claims": [asdict(claim) for claim in claims],
            "update_seconds": elapsed, "checkpoint_bytes": destination.stat().st_size,
            "trainable_parameters": 0, "checkpoint": str(relative),
        }

    def close(self):
        self.mapper = None
