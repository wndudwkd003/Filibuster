"""Per-item, per-agent test-time LoRA updates using only debate-visible text."""

from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from tempfile import NamedTemporaryFile

from .schema import seed_for, stable_id
from .selective_evidence import selective_claims


def training_text(method, sample, agent, history, interval, max_claims, learned=None):
    recent = [turn for group in history[-interval:] for turn in group]
    if method == "raw":
        return "\n\n".join(turn.public_text() for turn in recent), len(recent), []
    claims = selective_claims(sample, agent, history, interval, max_claims, learned or ())
    return "\n".join(claim.target() for claim in claims), len(claims), [claim.id for claim in claims]


def raw_training_target(tokenizer, history, interval, cap):
    """Prefer recent rounds and share a partially fitting round across speakers."""
    selected = []
    remaining = cap
    for turns in reversed(history[-interval:]):
        entries = [
            (f"{turn.round}:{turn.agent}", tokenizer.encode(turn.public_text() + "\n\n", add_special_tokens=False))
            for turn in turns
        ]
        demand = sum(len(ids) for _, ids in entries)
        if demand <= remaining:
            selected.append(entries)
            remaining -= demand
        elif entries:
            allotment, extra = divmod(remaining, len(entries))
            selected.append([(key, ids[:allotment + (i < extra)]) for i, (key, ids) in enumerate(entries)])
            break
        if not remaining:
            break
    entries = [(key, ids) for group in reversed(selected) for key, ids in group if ids]
    return [token for _, ids in entries for token in ids], [key for key, _ in entries]


def selective_training_target(tokenizer, sample, agent, history, interval, cap, max_claims, learned):
    """Pack complete verified claims and retain the provenance of each included target."""
    target, retained = [], []
    for claim in selective_claims(sample, agent, history, interval, max_claims, learned):
        tokens = tokenizer.encode(claim.target() + "\n", add_special_tokens=False)
        if len(target) + len(tokens) <= cap:
            retained.append(claim)
            target.extend(tokens)
    return target, retained


def source_exposure(history, interval, cap):
    turns = [turn for group in history[-interval:] for turn in group]
    return {"source_first_round": turns[0].round if turns else None,
            "source_turn_count": len(turns), "token_budget": cap}


class LoRATTT:
    def __init__(self, backend, path, settings, model_alias):
        import torch
        from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
        from safetensors.torch import load_file, save_file

        self.torch = torch
        self.backend = backend
        self.path = path
        self.settings = settings
        self.read_state = get_peft_model_state_dict
        self.write_state = set_peft_model_state_dict
        self.save_file = save_file
        self.load_file = load_file
        cfg = LoraConfig(
            r=settings.get("rank", 8), lora_alpha=settings.get("alpha", 16),
            lora_dropout=settings.get("dropout", 0.0),
            target_modules=settings.get("target_modules", ["qkv_proj"] if model_alias == "phi4_mini" else ["q_proj", "v_proj"]),
            bias="none", task_type="CAUSAL_LM",
        )
        if getattr(backend.backend.model, "is_loaded_in_4bit", False):
            from peft import prepare_model_for_kbit_training

            prepare_model_for_kbit_training(backend.backend.model, use_gradient_checkpointing=False)
        with torch.random.fork_rng():
            torch.manual_seed(seed_for("lora-initial-v1", model_alias))
            backend.backend.model = get_peft_model(backend.backend.model, cfg)
        self.model = backend.backend.model.eval()
        self.parameters = [p for p in self.model.parameters() if p.requires_grad]
        self.initial = {k: v.detach().cpu().clone() for k, v in self.read_state(self.model).items()}

    def select(self, state):
        checkpoint = state.get("checkpoint") if isinstance(state, dict) else state
        weights = self.load_file(str(self.path / checkpoint)) if checkpoint else self.initial
        self.write_state(self.model, weights)

    def generate(self, keys, requests, states, phase):
        outputs = []
        for (item, agent), request in zip(keys, requests, strict=True):
            self.select(states[item].get(str(agent)))
            outputs.extend(self.backend.generate([request], phase=phase, use_cache=False))
        return outputs

    def update(self, sample, agent, history, state, step):
        interval = self.settings.get("update_interval", 4)
        if step == 0 or step % interval:
            return state, None
        learned = state.get("learned", []) if isinstance(state, dict) else []
        method = self.settings["training_data"]
        tokenizer = self.backend.backend.tokenizer
        cap = self.settings.get("train_tokens", 256)
        recent_rounds = interval + int(step == interval)
        started = perf_counter()
        claims, turn_ids = [], []
        if method == "raw":
            target, turn_ids = raw_training_target(tokenizer, history, recent_rounds, cap)
            examples = len(turn_ids)
        else:
            target, claims = selective_training_target(
                tokenizer, sample, agent, history, recent_rounds, cap, self.settings.get("max_claims", 8), learned,
            )
            examples = len(claims)
            turn_ids = list(dict.fromkeys(claim.turn_id for claim in claims))
        exposure = source_exposure(history, recent_rounds, cap)
        if not target:
            return state, {"agent": agent, "examples": 0, "steps": 0, "target_tokens": 0, **exposure,
                           "update_seconds": perf_counter() - started}
        self.select(state)
        torch = self.torch
        prefix = tokenizer.encode("Recall the evidence available in this debate.\n", add_special_tokens=False)
        ids = torch.tensor([prefix + target], device=self.model.device)
        labels = torch.tensor([[-100] * len(prefix) + target], device=self.model.device)
        optimizer = torch.optim.AdamW(self.parameters, lr=self.settings.get("learning_rate", 1e-4))
        self.model.train()
        losses = []
        n_steps = self.settings.get("gradient_steps", 3)
        with torch.random.fork_rng():
            torch.manual_seed(seed_for(sample.id, agent, step, "lora-update"))
            for _ in range(n_steps):
                optimizer.zero_grad(set_to_none=True)
                loss = self.model(input_ids=ids, labels=labels, use_cache=False).loss
                loss.backward()
                optimizer.step()
                losses.append(loss.detach().item())
        self.model.eval()
        optimizer.zero_grad(set_to_none=True)
        relative = Path("adapters") / stable_id(sample.id)[:16] / f"r{step}-agent{agent}.safetensors"
        destination = self.path / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=destination.parent, delete=False) as temporary:
            pending = Path(temporary.name)
        self.save_file({name: param.detach().cpu().contiguous() for name, param in self.read_state(self.model).items()}, str(pending))
        pending.replace(destination)
        claim_ids = {claim.id for claim in claims}
        return {"checkpoint": str(relative), "learned": sorted(set(learned) | claim_ids)}, {
            "agent": agent, "steps": n_steps, "examples": examples, "target_tokens": len(target), **exposure,
            "source_ids": sorted({key for claim in claims for key in claim.source_ids}), "turn_ids": turn_ids,
            "claims": [asdict(claim) for claim in claims],
            "losses": losses, "update_seconds": perf_counter() - started,
            "trainable_parameters": sum(p.numel() for p in self.parameters),
            "checkpoint": str(relative), "checkpoint_bytes": destination.stat().st_size,
        }

    def close(self):
        self.backend.backend.model = self.model.unload().eval()
