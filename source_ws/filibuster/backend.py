"""Model gateways. Rent one engine per worker and batch all ready requests."""

import json
import hashlib
import re
from array import array
from collections import OrderedDict
from functools import cached_property
from pathlib import Path
from sys import getsizeof
from time import perf_counter
from typing import Protocol

from .schema import DEBATE_RESPONSE_SCHEMA, Generation, Request


RECALL_RESPONSE_SCHEMA = {
    "type": "object", "required": ["recalled"], "additionalProperties": False,
    "properties": {"recalled": {"type": "array", "maxItems": 8,
                                "items": {"type": "string", "minLength": 1, "maxLength": 240}}},
}


def response_schema(request):
    if request.recall_json:
        return RECALL_RESPONSE_SCHEMA
    return DEBATE_RESPONSE_SCHEMA if request.structured_json else None


def _vllm_structured_options(request):
    schema = response_schema(request)
    if schema is None:
        return {}
    from vllm.sampling_params import StructuredOutputsParams

    return {"structured_outputs": StructuredOutputsParams(json=schema)}


class Backend(Protocol):
    max_model_len: int

    def generate(self, requests: list[Request]) -> list[Generation]: ...
    def count(self, request: Request) -> int: ...
    def count_text(self, text: str) -> int: ...
    def clip(self, text: str, tokens: int) -> str: ...
    def capacity(self) -> dict: ...
    def clear_prefix_cache(self) -> bool: ...
    def stats(self) -> dict: ...


def _overflow(request: Request, tokens: int, limit: int) -> Generation:
    return Generation(
        text="",
        input_tokens=tokens,
        output_tokens=0,
        finish_reason="context_overflow",
        extra={"max_model_len": limit, "max_tokens_requested": request.max_tokens},
    )


def _gpu_memory(device=None) -> dict:
    import torch

    if not torch.cuda.is_initialized():
        return {}
    device = torch.cuda.current_device() if device is None else device
    free, total = torch.cuda.mem_get_info(device)
    properties = torch.cuda.get_device_properties(device)
    return {
        "gpu_name": properties.name,
        "cuda_device_index": device,
        "compute_capability": [properties.major, properties.minor],
        "total_bytes": total,
        "device_free_bytes_at_read": free,
        "device_used_bytes_at_read": total - free,
        "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "torch_peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
    }


class WorkerStats:
    def filibuster_memory(self) -> dict:
        return _gpu_memory()


def _timing(metrics, input_tokens: int, output_tokens: int, cached_tokens: int) -> dict:
    if metrics is None:
        return {}
    first = getattr(metrics, "first_token_ts", 0)
    last = getattr(metrics, "last_token_ts", 0)
    scheduled = getattr(metrics, "scheduled_ts", 0)
    prefill = first - scheduled if 0 < scheduled < first else None
    decode = last - first if 0 < first < last else None
    first_latency = getattr(metrics, "first_token_latency", None)
    return {
        "first_token_latency_seconds": first_latency,
        "request_latency_seconds": first_latency + (decode or 0) if first_latency else None,
        "prefill_seconds": prefill,
        "decode_seconds": decode,
        "prefill_tokens_per_second": (input_tokens - cached_tokens) / prefill if prefill else None,
        "decode_tokens_per_second": (output_tokens - 1) / decode if decode else None,
        "preemptions": getattr(metrics, "num_preemptions", None),
    }


class _TrackedBackend:
    def __init__(self, config: dict, runtime: dict):
        self.config = config
        self.runtime = runtime
        model_limit = config.get("max_context", 131072)
        self.max_model_len = min(model_limit, runtime.get("max_model_len", 131072))
        self._batches = 0
        self._model_calls = 0
        self._input_tokens = 0
        self._output_tokens = 0
        self._wall_seconds = 0.0

    def _account(self, generations: list[Generation], elapsed: float):
        self._batches += 1
        self._model_calls += len(generations)
        self._input_tokens += sum(item.input_tokens for item in generations)
        self._output_tokens += sum(item.output_tokens for item in generations)
        self._wall_seconds += elapsed

    def capacity(self) -> dict:
        return {
            "max_model_len": self.max_model_len,
            "max_num_seqs": 1,
            "max_num_batched_tokens": None,
            "kv_cache_size_tokens": None,
            "kv_cache_max_concurrency": None,
            "tensor_parallel_size": 1,
            "supports_concurrent_batch": False,
        }

    def clear_prefix_cache(self) -> bool:
        return False

    def stats(self) -> dict:
        return {
            "backend": self.__class__.__name__,
            "model": self.config.get("repo_id"),
            "revision": self.config.get("revision"),
            "declared_weight_precision": self.config.get("weight_precision"),
            **self.capacity(),
            "model_calls": self._model_calls,
            "batches": self._batches,
            "input_tokens": self._input_tokens,
            "output_tokens": self._output_tokens,
            "batch_wall_seconds": self._wall_seconds,
            "end_to_end_output_tokens_per_second": (
                self._output_tokens / self._wall_seconds if self._wall_seconds else None
            ),
        }


class _ChatBackend(_TrackedBackend):
    def __init__(self, config: dict, runtime: dict):
        super().__init__(config, runtime)
        self._cache_limit = runtime.get("tokenizer_cache_requests", 2 * runtime.get("request_batch", 128))
        self._cache_byte_limit = runtime.get("tokenizer_cache_bytes", 64 * 1024**2)
        self._cache_bytes = 0
        self._cached_ids = OrderedDict()

    def load_hf_tokenizer(self, location, **options):
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(location, **options, **self.config.get("tokenizer_options", {}))

    def render_prompt(self, system: str, prompt: str, thinking: bool) -> str:
        messages = [{"role": "system", "content": system}] if system else []
        messages.append({"role": "user", "content": prompt})
        switch = self.config.get("thinking_switch")
        kwargs = {switch: thinking} if switch else {}
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **kwargs
        )

    def template_audit(self, thinking: bool) -> dict:
        prompt = "FILIBUSTER_TEMPLATE_CHECK"
        rendered = self.render_prompt("", prompt, thinking)
        switch = self.config.get("thinking_switch")
        other = self.render_prompt("", prompt, not thinking) if switch else rendered
        return {
            "tokenizer_class": type(self.tokenizer).__name__,
            "chat_template_sha256": hashlib.sha256((self.tokenizer.chat_template or "").encode()).hexdigest(),
            "thinking_requested": thinking, "thinking_switch": switch,
            "thinking_switch_changes_rendering": rendered != other if switch else None,
            "assistant_prefix": rendered.split(prompt, 1)[-1],
        }

    def _render_ids(self, system: str, prompt: str, thinking: bool) -> array:
        text = self.render_prompt(system, prompt, thinking)
        return array("I", self.tokenizer.encode(text, add_special_tokens=False))

    def token_ids(self, request: Request) -> array:
        key = request.system, request.prompt, request.thinking
        hit = self._cached_ids.get(key)
        if hit:
            self._cached_ids.move_to_end(key)
            return hit[0]
        ids = self._render_ids(*key)
        size = getsizeof(key) + getsizeof(request.system) + getsizeof(request.prompt) + getsizeof(ids)
        if self._cache_limit > 0 and size <= self._cache_byte_limit:
            self._cached_ids[key] = (ids, size)
            self._cache_bytes += size
            while len(self._cached_ids) > self._cache_limit or self._cache_bytes > self._cache_byte_limit:
                _, (_, discarded) = self._cached_ids.popitem(last=False)
                self._cache_bytes -= discarded
        return ids

    def count(self, request: Request) -> int:
        return len(self.token_ids(request))

    def count_text(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def clip(self, text: str, tokens: int) -> str:
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if len(ids) <= tokens:
            return text
        return self.tokenizer.decode(ids[:max(0, tokens)], clean_up_tokenization_spaces=False)

    def _prepare(self, requests: list[Request]):
        pending = []
        output = []
        for index, request in enumerate(requests):
            ids = self.token_ids(request)
            if len(ids) + request.max_tokens > self.max_model_len:
                output.append(_overflow(request, len(ids), self.max_model_len))
            else:
                pending.append((index, request, ids))
                output.append(None)
        return pending, output


class VLLMBackend(_ChatBackend):
    def __init__(self, config: dict, runtime: dict):
        from vllm import LLM

        super().__init__(config, runtime)
        options = {
            "model": config["repo_id"],
            "revision": config["revision"],
            "tokenizer_revision": config["revision"],
            "tokenizer_mode": "hf",
            "dtype": config.get("dtype", "bfloat16"),
            "trust_remote_code": config.get("trust_remote_code", False),
            "max_model_len": self.max_model_len,
            "tensor_parallel_size": runtime.get("tensor_parallel_size", 1),
            "max_num_seqs": runtime.get("max_num_seqs", 128),
            "max_num_batched_tokens": runtime.get("max_num_batched_tokens", 32768),
            "gpu_memory_utilization": runtime.get("gpu_memory_utilization", 0.88),
            "enable_prefix_caching": runtime.get("enable_prefix_caching", True),
            "enable_chunked_prefill": True,
            "disable_log_stats": False,
            "worker_extension_cls": f"{__name__}.WorkerStats",
        }
        options.update(config.get("vllm", {}))
        options.update(runtime.get("vllm", {}))
        if runtime.get("max_num_active_seqs") is not None:
            options["max_num_active_seqs"] = runtime["max_num_active_seqs"]
        if runtime.get("cache_dir"):
            options["download_dir"] = str(Path(runtime["cache_dir"]).expanduser())
        start = perf_counter()
        self.engine = LLM(**options)
        self.tokenizer = (
            self.load_hf_tokenizer(
                options.get("tokenizer", options["model"]), revision=options["tokenizer_revision"],
                trust_remote_code=options["trust_remote_code"], cache_dir=options.get("download_dir"),
            )
            if config.get("tokenizer_options")
            else self.engine.get_tokenizer()
        )
        self.options = options
        self.load_seconds = perf_counter() - start
        self.max_model_len = self.engine.model_config.max_model_len

    def generate(self, requests: list[Request]) -> list[Generation]:
        from vllm import SamplingParams

        pending, output = self._prepare(requests)
        if not pending:
            return output

        prompts = [{"prompt_token_ids": ids.tolist()} for _, _, ids in pending]
        options = [
            SamplingParams(
                seed=request.seed,
                max_tokens=request.max_tokens,
                temperature=request.temperature,
                top_p=request.top_p,
                logprobs=0 if self.runtime.get("logprobs") else None,
                skip_special_tokens=not request.thinking,
                **_vllm_structured_options(request),
            )
            for _, request, _ in pending
        ]
        start = perf_counter()
        results = self.engine.generate(prompts, options, use_tqdm=False)
        elapsed = perf_counter() - start
        generated = []
        for (index, _, ids), result in zip(pending, results, strict=True):
            token_count = len(result.prompt_token_ids or ids)
            cached = result.num_cached_tokens or 0
            completion = result.outputs[0] if result.outputs else None
            output_tokens = len(completion.token_ids) if completion is not None else 0
            detail = _timing(result.metrics, token_count, output_tokens, cached)
            detail["cached_input_tokens"] = cached
            detail["batch_size"] = len(pending)
            detail["batch_wall_seconds"] = elapsed
            if completion is not None:
                detail["stop_reason"] = completion.stop_reason
                detail["cumulative_logprob"] = completion.cumulative_logprob
                if completion.logprobs is not None:
                    detail["sampled_token_logprobs"] = [
                        float(distribution[token].logprob)
                        for token, distribution in zip(
                            completion.token_ids, completion.logprobs, strict=True
                        )
                    ]
            if result.error is not None:
                detail["error"] = result.error.message
            generation = Generation(
                text=completion.text if completion is not None else "",
                input_tokens=token_count,
                output_tokens=output_tokens,
                finish_reason=completion.finish_reason if completion is not None else "generation_error",
                wall_seconds=detail.get("request_latency_seconds") or elapsed,
                extra=detail,
            )
            output[index] = generation
            generated.append(generation)
        self._account(generated, elapsed)
        return output

    def stats(self) -> dict:
        use_worker_stats = self.options["worker_extension_cls"] == f"{__name__}.WorkerStats"
        return {
            **super().stats(),
            "model_load_seconds": self.load_seconds,
            "gpu_memory": self.engine.collective_rpc("filibuster_memory") if use_worker_stats else [],
            "quantization": self.engine.model_config.quantization,
            "prefix_cache_enabled": self.options["enable_prefix_caching"],
        }

    def capacity(self) -> dict:
        engine = self.engine.llm_engine.vllm_config
        scheduler = engine.scheduler_config
        cache = engine.cache_config
        return {
            "max_model_len": self.max_model_len,
            "max_num_seqs": scheduler.max_num_seqs,
            "max_num_active_seqs": scheduler.max_num_active_seqs or scheduler.max_num_seqs,
            "max_num_batched_tokens": scheduler.max_num_batched_tokens,
            "kv_cache_size_tokens": cache.kv_cache_size_tokens,
            "kv_cache_max_concurrency": cache.kv_cache_max_concurrency,
            "tensor_parallel_size": engine.parallel_config.tensor_parallel_size,
            "supports_concurrent_batch": True,
        }

    def clear_prefix_cache(self) -> bool:
        return not self.options["enable_prefix_caching"] or self.engine.reset_prefix_cache()


class TransformersBackend(_ChatBackend):
    """Compatibility path with individually seeded requests."""

    def __init__(self, config: dict, runtime: dict):
        import transformers

        super().__init__(config, runtime)
        location = config["repo_id"]
        options = {
            "revision": config["revision"],
            "trust_remote_code": config.get("trust_remote_code", False),
            "cache_dir": runtime.get("cache_dir"),
        }
        model_class = getattr(transformers, config.get("transformers_model_class", "AutoModelForCausalLM"))
        start = perf_counter()
        self.tokenizer = self.load_hf_tokenizer(location, **options)
        dtype_argument = "dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"
        options[dtype_argument] = config.get("dtype", "bfloat16")
        if runtime.get("quantization") == "nf4":
            import torch

            options["quantization_config"] = transformers.BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
            )
        if runtime.get("max_memory"):
            options["max_memory"] = {int(k) if str(k).isdecimal() else k: v for k, v in runtime["max_memory"].items()}
        self.model = model_class.from_pretrained(
            location,
            device_map=runtime.get("device_map", "auto"),
            **options,
        ).eval()
        self.load_seconds = perf_counter() - start

    @cached_property
    def structured_tokenizer_data(self):
        from lmformatenforcer import TokenEnforcerTokenizerData

        tokenizer = self.tokenizer
        leading = tokenizer.encode("0", add_special_tokens=False)[-1]
        special = set(tokenizer.all_special_ids)
        pieces = []
        for token in range(len(tokenizer)):
            if token not in special:
                decoded = tokenizer.decode([leading, token])[1:]
                if decoded:
                    pieces.append((token, decoded, len(decoded) > len(tokenizer.decode([token]))))
        return TokenEnforcerTokenizerData(
            pieces, lambda ids: tokenizer.decode(ids).rstrip("\ufffd"), tokenizer.eos_token_id,
            use_bitmask=False, vocab_size=len(tokenizer),
        )

    def structured_options(self, request):
        schema = response_schema(request)
        if schema is None:
            return {}
        from lmformatenforcer import JsonSchemaParser, TokenEnforcer

        enforcer = TokenEnforcer(self.structured_tokenizer_data, JsonSchemaParser(schema))
        enforcer.root_parser.config.force_json_field_order = True
        return {
            "prefix_allowed_tokens_fn": lambda _, tokens: enforcer.get_allowed_tokens(tokens.tolist()).allowed_tokens,
            "eos_token_id": self.tokenizer.eos_token_id,
        }

    def generate(self, requests: list[Request]) -> list[Generation]:
        import torch

        pending, output = self._prepare(requests)
        for index, request, ids in pending:
            start = perf_counter()
            input_ids = torch.tensor([ids], device=self.model.device)
            sample = request.temperature > 0
            sampling = {"temperature": request.temperature, "top_p": request.top_p, "top_k": 0} if sample else {}
            gpu_devices = list(range(torch.cuda.device_count())) if input_ids.is_cuda else []
            with torch.inference_mode(), torch.random.fork_rng(devices=gpu_devices):
                torch.manual_seed(request.seed)
                result = self.model.generate(
                    input_ids=input_ids,
                    attention_mask=torch.ones_like(input_ids),
                    do_sample=sample,
                    max_new_tokens=request.max_tokens,
                    **sampling,
                    **self.structured_options(request),
                )
            tokens = result[0, len(ids):].tolist()
            eos = self.tokenizer.eos_token_id if request.structured_json or request.recall_json else self.model.generation_config.eos_token_id
            stop_ids = eos if isinstance(eos, (list, tuple)) else [eos]
            elapsed = perf_counter() - start
            generation = Generation(
                text=self.tokenizer.decode(tokens, skip_special_tokens=not request.thinking),
                input_tokens=len(ids),
                output_tokens=len(tokens),
                finish_reason="stop" if (tokens and tokens[-1] in stop_ids) else "length",
                wall_seconds=elapsed,
            )
            self._account([generation], elapsed)
            output[index] = generation
        return output

    def stats(self) -> dict:
        weights = {}
        devices = set()
        for parameter in self.model.parameters():
            dtype = str(parameter.dtype).removeprefix("torch.")
            weights[dtype] = weights.get(dtype, 0) + parameter.numel() * parameter.element_size()
            if parameter.is_cuda:
                devices.add(parameter.device.index)
        quantization = getattr(self.model, "hf_quantizer", None)
        method = quantization.quantization_config.quant_method if quantization is not None else None
        return {
            **super().stats(), "model_load_seconds": self.load_seconds,
            "gpu_memory": [_gpu_memory(device) for device in sorted(devices)],
            "quantization": method, "loaded_weight_bytes_by_dtype": weights,
        }


class MockBackend(_TrackedBackend):
    """Deterministic offline fixture for testing the pipeline."""

    def capacity(self) -> dict:
        return {
            **super().capacity(),
            "max_num_seqs": self.runtime.get("max_num_seqs", 128),
            "max_num_active_seqs": self.runtime.get("max_num_active_seqs", self.runtime.get("max_num_seqs", 128)),
            "max_num_batched_tokens": self.runtime.get("max_num_batched_tokens", 32768),
            "supports_concurrent_batch": True,
        }

    def clear_prefix_cache(self) -> bool:
        return True

    def count_text(self, text: str) -> int:
        return len(re.findall(r"\w+|[^\w\s]", text))

    def clip(self, text: str, tokens: int) -> str:
        matches = list(re.finditer(r"\w+|[^\w\s]", text))
        if tokens >= len(matches):
            return text
        return text[:matches[tokens - 1].end()] if tokens > 0 else ""

    def count(self, request: Request) -> int:
        return self.count_text(request.system + "\n" + request.prompt) + 4

    def _response(self, request: Request) -> str:
        sources = re.findall(r"^\s*\[([^\]\n]+)\]\s*([^\n]+)", request.prompt, re.MULTILINE)
        evidence = [f"[{key}] {text}" for key, text in sources[:3]]
        if '"recalled"' in request.prompt:
            return json.dumps({"recalled": evidence})
        if "summar" in request.system.casefold():
            return "\n".join(f"[{key}] {value}" for key, value in sources[:4]) or "No source claims recalled."
        return json.dumps({
            "answer": ("A", "B", "C")[request.seed % 3],
            "reasoning": f"Synthetic fixture response for generation seed {request.seed}.",
            "evidence": evidence,
            "counterarguments": [],
            "revision_reason": "",
            "confidence": 0.5,
        })

    def generate(self, requests: list[Request]) -> list[Generation]:
        output = []
        duration = perf_counter()
        for request in requests:
            input_tokens = self.count(request)
            if input_tokens + request.max_tokens > self.max_model_len:
                output.append(_overflow(request, input_tokens, self.max_model_len))
            else:
                text = self._response(request)
                finish = "length" if self.count_text(text) > request.max_tokens else "stop"
                text = self.clip(text, request.max_tokens)
                output.append(Generation(
                    text=text, input_tokens=input_tokens, output_tokens=self.count_text(text),
                    finish_reason=finish, extra={"synthetic": True},
                ))
        actual = [item for item in output if item.finish_reason != "context_overflow"]
        if actual:
            self._account(actual, perf_counter() - duration)
        return output


BACKENDS = {"vllm": VLLMBackend, "transformers": TransformersBackend, "mock": MockBackend}


def make_backend(model_alias: str, config: dict, runtime: dict) -> Backend:
    engine = BACKENDS[runtime.get("backend", "vllm")]
    return engine({**config, "alias": model_alias}, runtime)
