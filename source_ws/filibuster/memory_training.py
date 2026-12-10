"""Train a same-backbone adapter generator on the frozen preparation corpus."""

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
from random import Random
from tempfile import NamedTemporaryFile
from time import perf_counter

from .backend import make_backend
from .config import PROJECT
from .memory_corpus import prepare_memory_corpus, sha256
from .queue import json_file
from .store import write_json, write_jsonl


METHODS = ("generative_adapter", "state_aligned")


def make_mapper(method, model, parameters):
    if method == "generative_adapter":
        from .generative_adapter import GenerativeAdapter

        return GenerativeAdapter(model, **parameters)
    if method == "state_aligned":
        from .state_aligned import StateAlignedAdapter

        return StateAlignedAdapter(model, **parameters)
    raise ValueError(f"Unknown generated adapter method {method}.")


def save_weights(path, tensors):
    from safetensors.torch import save_file

    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temp = Path(file.name)
    save_file({key: value.detach().cpu().contiguous() for key, value in tensors.items()}, str(temp))
    temp.replace(path)
    return path


def load_mapper(path, method, backend, model_alias, model_config, runtime, settings):
    from safetensors.torch import load_file

    manifest_path = path.with_suffix(".json")
    if settings.get("manifest_sha256") and sha256(manifest_path) != settings["manifest_sha256"]:
        raise ValueError("Generated adapter metadata changed after the experiment was queued.")
    manifest = json_file(manifest_path)
    expected = (method, model_alias, model_config["revision"], runtime.get("quantization"))
    actual = tuple(manifest[key] for key in ("method", "model", "revision", "quantization"))
    digest = manifest["weights_sha256"]
    if expected != actual or digest != settings.get("weights_sha256", digest) or sha256(path) != digest:
        raise ValueError("Generated adapter weights do not match the current method, pinned backbone, or precision.")
    mapper = make_mapper(method, backend.backend.model, manifest["mapping"])
    mapper.load_state_dict(load_file(path))
    return mapper.eval()


def _tokens(tokenizer, row, device, limits):
    import torch

    texts = ((row["history"], limits["history"]), (row["query"], limits["query"]), (row["target"], limits["target"]))
    ids = [tokenizer.encode(text, add_special_tokens=False)[:cap] for text, cap in texts]
    return [torch.tensor([part], device=device, dtype=torch.long) for part in ids]


def _objective(method, mapper, history, query, target, chunk_tokens, window_tokens, task_alignment):
    if method == "generative_adapter":
        return {"loss": mapper.loss(query, history, target, chunk_tokens)}
    from .state_aligned import alignment_loss

    return alignment_loss(mapper, history, query, target, chunk_size=chunk_tokens,
                          window=window_tokens, task_alignment=task_alignment)


def train_memory(args):
    import torch

    corpus = args.corpus.resolve()
    sources = json_file(corpus / "manifest.json")
    if sources["source"] != "official_training_archives" or not sources["excluded_evaluation_splits"]:
        raise SystemExit("Prepare a memory-training corpus with audited evaluation exclusion.")
    records = {}
    for split in ("train", "validation"):
        frozen = sources["outputs"][split]
        path = corpus / frozen["file"]
        if sha256(path) != frozen["sha256"]:
            raise SystemExit(f"The frozen {split} corpus checksum differs.")
        with path.open(encoding="utf-8") as stream:
            records[split] = [json.loads(line) for line in stream]

    if args.device == "cuda" and os.environ.get("CUDA_VISIBLE_DEVICES") != "3":
        raise SystemExit("Launch memory training with CUDA_VISIBLE_DEVICES=3 on this workspace.")
    torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(args.seed)
    model = json_file(PROJECT / "configs/models.json")[args.model]
    runtime = {"backend": "transformers", "device_map": {"": args.device}, "quantization": args.quantization}
    start = perf_counter()
    backend = make_backend(args.model, model, runtime)
    device = backend.model.device
    options = {"rank": args.rank, "layers": args.layers}
    if args.method == "generative_adapter":
        options["memory_dim"] = args.memory_dim
    else:
        options["slots"] = args.slots
    mapper = make_mapper(args.method, backend.model, options)
    backend.model.eval()
    optimizer = torch.optim.AdamW(mapper.parameters(), lr=args.learning_rate)
    limits = {"history": args.history_tokens, "query": args.query_tokens, "target": args.target_tokens}
    history = []
    rng = Random(args.seed)

    for split, count in (("train", args.steps), ("validation", args.validation_steps)):
        if not count:
            continue
        examples = records[split].copy()
        rng.shuffle(examples)
        done = 0
        while done < count:
            before = done
            for row in examples:
                context, query, target = _tokens(backend.tokenizer, row, device, limits)
                if not all(ids.numel() for ids in (context, query, target)):
                    continue
                window = args.window_tokens
                if args.method == "state_aligned" and args.zero_history_every and (done + 1) % args.zero_history_every == 0:
                    window = 0
                if args.method == "state_aligned" and context.shape[1] <= window:
                    continue
                task_alignment = (done >= args.distill_steps) if split == "train" else (args.steps > args.distill_steps)
                with nullcontext() if split == "train" else torch.no_grad():
                    output = _objective(args.method, mapper, context, query, target, args.chunk_tokens, window, task_alignment)
                if split == "train":
                    optimizer.zero_grad(set_to_none=True)
                    output["loss"].backward()
                    torch.nn.utils.clip_grad_norm_(mapper.parameters(), 1.)
                    optimizer.step()
                values = {**{key: value.detach().item() for key, value in output.items()}, "split": split,
                          "step": done + 1, "item_id": row["id"], "task_alignment": task_alignment,
                          "history_tokens": context.shape[1], "target_tokens": target.shape[1],
                          "student_window_tokens": window if args.method == "state_aligned" else 0}
                history.append(values)
                done += 1
                if done == 1 or done % 32 == 0 or done == count:
                    print(f"{split} {done}/{count} · loss {values['loss']:.5f}", flush=True)
                if done == count:
                    break
            if done == before:
                raise SystemExit("No corpus inputs fit the configured training history/window.")

    path = save_weights(args.output, mapper.state_dict())
    write_jsonl(path.with_suffix(".metrics.jsonl"), history)
    write_json(path.with_suffix(".json"), {
        "method": args.method, "model": args.model, "revision": model["revision"], "quantization": args.quantization,
        "mapping": options, "weights_sha256": sha256(path), "corpus_manifest": str(corpus / "manifest.json"),
        "corpus_sha256": sha256(corpus / "manifest.json"), "seed": args.seed, "steps": args.steps,
        "distill_steps": min(args.distill_steps, args.steps) if args.method == "state_aligned" else 0,
        "limits": limits, "chunk_tokens": args.chunk_tokens, "window_tokens": args.window_tokens,
        "zero_history_every": args.zero_history_every if args.method == "state_aligned" else 0,
        "learning_rate": args.learning_rate, "training_wall_seconds": perf_counter() - start,
        "trainable_parameters": sum(parameter.numel() for parameter in mapper.parameters()),
    })
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--data", required=True, type=Path)
    prepare.add_argument("--output", required=True, type=Path)
    prepare.add_argument("--per-dataset", default=256, type=int)
    train = commands.add_parser("train")
    train.add_argument("--corpus", required=True, type=Path)
    train.add_argument("--output", required=True, type=Path)
    train.add_argument("--method", required=True, choices=METHODS)
    train.add_argument("--model", default="phi4_mini", choices=sorted(json_file(PROJECT / "configs/models.json")))
    train.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    train.add_argument("--quantization", choices=("nf4",))
    train.add_argument("--layers", nargs="+", type=int)
    train.add_argument("--learning-rate", type=float, default=1e-4)
    for key, default in {
        "steps": 512, "distill-steps": 256, "validation-steps": 8, "seed": 42, "cpu-threads": 2,
        "rank": 8, "memory-dim": 32, "slots": 16, "history-tokens": 512, "query-tokens": 48,
        "target-tokens": 80, "chunk-tokens": 256, "window-tokens": 128, "zero-history-every": 4,
    }.items():
        train.add_argument(f"--{key}", type=int, default=default)
    args = parser.parse_args()
    if args.command == "prepare":
        if args.per_dataset <= 0:
            parser.error("Corpus size must be positive.")
        print(prepare_memory_corpus(args.data, args.output, args.per_dataset))
    else:
        if args.steps <= 0 or args.chunk_tokens <= 0 or args.output.suffix != ".safetensors":
            parser.error("Use positive generation training steps/chunks and a .safetensors output.")
        print(train_memory(args))


if __name__ == "__main__":
    main()
