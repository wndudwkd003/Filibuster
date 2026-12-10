"""Context strategies share one render interface and portable, per-debate state."""

import math
import re
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, field, replace
from functools import lru_cache
from time import perf_counter

from .backend import Backend
from .config import NO_HISTORY_CONTEXTS
from .evaluation import citation_labels
from .prompts import HISTORY, with_history
from .schema import Generation, Request, Turn


COMPRESSOR_ID = "microsoft/llmlingua-2-xlm-roberta-large-meetingbank"
COMPRESSOR_REVISION = "ebaba9b0e874dadd3003ffcff828e4397e568089"


@dataclass
class ContextView:
    text: str
    turn_ids: list[str]
    extra: dict = field(default_factory=dict)


def _turn_id(turn: Turn) -> str:
    return f"{turn.round}:{turn.agent}"


def _round_entries(history: list[list[Turn]]) -> list[list[tuple[str, str]]]:
    return [
        [(_turn_id(turn), turn.public_text()) for turn in round_turns]
        for round_turns in history
    ]


def _combine(prefix: str, entries: list[tuple[str, str]]) -> str:
    lines = [prefix] if prefix else []
    lines.extend(text for _, text in entries)
    return "\n\n".join(lines)


def _entries(groups: list[list[tuple[str, str]]]) -> list[tuple[str, str]]:
    return [entry for group in groups for entry in group]


def cited_sources(text: str, source_ids: set[str]) -> list[str]:
    keys = {source_id.casefold(): source_id for source_id in source_ids}
    marked = citation_labels(text)
    for field in re.findall(r"^Evidence: (.+)$", text, re.MULTILINE):
        for part in field.split(" | "):
            marked.update(citation_labels(part, bare=True))
    return sorted({keys[mark] for mark in marked if mark in keys})


def audit_history(backend, history, source_ids):
    entries = _entries(_round_entries(history))
    return (
        backend.count_text(_combine("", entries)),
        {turn_id: cited_sources(text, source_ids) for turn_id, text in entries},
    )


def audit_view(view, history_audit, source_ids):
    raw_tokens, sources_by_turn = history_audit
    retained = set(view.turn_ids)
    extra = view.extra
    summary_ids = extra.get("summary_input_turn_ids", []) if extra.get("summary_present") else []
    compressed_ids = set(extra.get("compressed_turn_ids", []))
    excluded = [turn_id for turn_id in sources_by_turn if turn_id not in retained]
    omitted = [turn_id for turn_id in excluded if turn_id not in summary_ids and turn_id not in compressed_ids]
    return {
        **extra, "turn_ids": view.turn_ids, "raw_history_tokens": raw_tokens,
        "history_input_bytes": len(view.text.encode("utf-8")),
        "excluded_raw_turn_ids": excluded, "omitted_turn_ids": omitted,
        "compression_active": bool(excluded or summary_ids or compressed_ids or extra.get("summary_present")),
        "archived_source_ids": sorted({source for sources in sources_by_turn.values() for source in sources}),
        "active_reference_ids": cited_sources(view.text, source_ids),
    }


class ContextManager:
    def __init__(self, settings: dict, backend: Backend):
        self.settings = settings
        self.backend = backend
        self._text_tokens = lru_cache(maxsize=16384)(backend.count_text)

    def initial(self) -> dict:
        return {}

    def snapshot(self, memory: dict) -> dict:
        return deepcopy(memory)

    def restore(self, snapshot: dict) -> dict:
        return deepcopy(snapshot)

    def stored_text(self, memory, history, view) -> str:
        return view.text

    def update_request(self, memory: dict, history: list[list[Turn]], request: Request) -> Request | None:
        return None

    def update(self, memory: dict, history: list[list[Turn]], generation: Generation | None) -> dict:
        return memory

    def render(self, memory: dict, history: list[list[Turn]], request: Request, budget: int) -> ContextView:
        entries = _entries(_round_entries(history))
        return self._view(request, budget, "", entries)

    def _limit(self, request: Request, budget: int, *, bound_history=True) -> int:
        limit = min(budget, self.backend.max_model_len - request.max_tokens)
        history_tokens = self.settings.get("history_tokens")
        if bound_history and history_tokens is not None:
            limit = min(limit, self._count(request, "") + history_tokens)
        return limit

    def _count(self, request: Request, text: str) -> int:
        return self.backend.count(with_history(request, text))

    def _view(
        self, request: Request, budget: int, prefix: str, entries: list[tuple[str, str]]
    ) -> ContextView:
        text = _combine(prefix, entries)
        tokens = self._count(request, text)
        return ContextView(
            text,
            [turn_id for turn_id, _ in entries],
            {"input_tokens": tokens, "input_budget": budget, "over_budget": tokens > budget},
        )

    def _fit_recent(
        self, request: Request, budget: int, prefix: str, groups: list[list[tuple[str, str]]]
    ) -> ContextView:
        # Use cached per-round counts to avoid repeatedly tokenizing the full history.
        # Check the final suffix with the model's actual chat template and separators.
        available = budget - self._count(request, prefix)
        left = len(groups)
        while left:
            size = self._text_tokens(_combine("", groups[left - 1]))
            if size > available:
                break
            available -= size
            left -= 1
        view = self._view(request, budget, prefix, _entries(groups[left:]))
        while view.extra["over_budget"] and left < len(groups):
            left += 1
            view = self._view(request, budget, prefix, _entries(groups[left:]))
        while left and not view.extra["over_budget"]:
            longer = self._view(request, budget, prefix, _entries(groups[left - 1:]))
            if longer.extra["over_budget"]:
                break
            left -= 1
            view = longer
        view.extra["dropped_raw_rounds"] = left
        return view


class FullHistory(ContextManager):
    def render(self, memory, history, request, budget):
        return super().render(memory, history, request, self._limit(request, budget, bound_history=False))


class SlidingWindow(ContextManager):
    def render(self, memory, history, request, budget):
        groups = _round_entries(history)
        return self._fit_recent(request, self._limit(request, budget), "", groups)


class NoHistory(ContextManager):
    def render(self, memory, history, request, budget):
        limit = self._limit(request, budget, bound_history=False)
        tokens = self.backend.count(request)
        return ContextView("", [], {
            "input_tokens": tokens, "input_budget": limit, "over_budget": tokens > limit,
            "history_omitted": True, "dropped_raw_rounds": len(history),
        })


class RecursiveSummary(ContextManager):
    def initial(self):
        return {"summary": "", "summarized_through": -1}

    def stored_text(self, memory, history, view):
        pending = [turns for turns in history if turns[0].round > memory["summarized_through"]]
        return _combine(memory["summary"], _entries(_round_entries(pending)))

    def update_request(self, memory, history, request):
        if not history:
            return None
        last = history[-1][0].round
        interval = max(1, self.settings.get("summary_update_interval", 4))
        if (last + 1) % interval or last <= memory["summarized_through"]:
            return None
        fresh = [turns for turns in history if turns[0].round > memory["summarized_through"]]
        text = _combine("", _entries(_round_entries(fresh)))
        return replace(
            request,
            system=(
                "Summarize the public debate transcript for agents continuing this discussion. "
                "Preserve concrete claims, source IDs, disagreements, key reasoning steps "
                "and unresolved issues. Keep the summary concise and use only the supplied text."
            ),
            prompt=(
                f"Problem\n{request.prompt}\n\n"
                f"Previous summary\n{memory['summary'] or '(empty)'}\n\n"
                f"New transcript\n{text}"
            ),
            max_tokens=self.settings.get("summary_max_tokens", 512),
            temperature=0.0,
            top_p=1.0,
            thinking=False,
            structured_json=False,
        )

    def update(self, memory, history, generation):
        if generation is None or not generation.text.strip():
            return memory
        return {
            "summary": generation.text.strip(),
            "summarized_through": history[-1][0].round,
            "summary_finish_reason": generation.finish_reason,
        }

    def render(self, memory, history, request, budget):
        limit = self._limit(request, budget)
        cursor = memory["summarized_through"]
        groups = _round_entries([turns for turns in history if turns[0].round > cursor])
        summary = memory["summary"]
        summary_label = "Summary of earlier rounds\n"
        prefix = summary_label + summary if summary else ""
        summary_clipped = False
        if prefix and self._count(request, prefix) > limit:
            available = max(0, limit - self._count(request, summary_label))
            clipped = self.backend.clip(summary, available)
            prefix = summary_label + clipped if clipped else ""
            while clipped and self._count(request, prefix) > limit:
                available -= 1
                clipped = self.backend.clip(summary, available)
                prefix = summary_label + clipped if clipped else ""
            summary_clipped = True
        view = self._fit_recent(request, limit, prefix, groups)
        stored_ids = [_turn_id(turn) for turns in history for turn in turns if turn.round <= cursor]
        view.extra.update(
            summarized_through=cursor,
            summary_input_turn_ids=stored_ids,
            summary_present=bool(prefix),
            summary_clipped=summary_clipped,
            summary_tokens=self.backend.count_text(prefix) if prefix else 0,
        )
        return view


@lru_cache(maxsize=16384)
def _terms(text: str) -> Counter:
    return Counter(re.findall(r"[a-z0-9][a-z0-9_-]{1,}", text.lower()))


def _bm25(query: str, texts: list[str]) -> list[float]:
    if not texts:
        return []
    documents = [_terms(text) for text in texts]
    lengths = [sum(doc.values()) for doc in documents]
    mean_length = sum(lengths) / len(lengths)
    if not mean_length:
        return [0.0] * len(texts)
    query_terms = _terms(query)
    frequencies = Counter(term for doc in documents for term in doc if term in query_terms)
    idf = {
        term: math.log(1 + (len(documents) - count + 0.5) / (count + 0.5))
        for term, count in frequencies.items()
    }
    scores = []
    for doc, length in zip(documents, lengths, strict=True):
        normalization = 1.2 * (0.25 + 0.75 * length / mean_length)
        scores.append(sum(
            weight * doc[term] * 2.2 / (doc[term] + normalization)
            for term, weight in idf.items() if term in doc
        ))
    return scores


class RetrievalMemory(ContextManager):
    def stored_text(self, memory, history, view):
        return _combine("", _entries(_round_entries(history)))

    def render(self, memory, history, request, budget):
        start = perf_counter()
        limit = self._limit(request, budget)
        groups = _round_entries(history)
        recent = max(0, self.settings.get("retrieval_recent_rounds", 1))
        pivot = max(0, len(groups) - recent)
        older = _entries(groups[:pivot])
        recent_view = self._fit_recent(request, limit, "", groups[pivot:])
        recent_ids = set(recent_view.turn_ids)
        selected = [entry for entry in _entries(groups[pivot:]) if entry[0] in recent_ids]

        query = request.prompt.rpartition(HISTORY)[0] or request.prompt
        query = query.partition("Question:\n")[2] or query
        scores = _bm25(query, [text for _, text in older])
        ordered = sorted(range(len(older)), key=lambda index: (scores[index], index), reverse=True)
        matches = []
        top_k = max(0, self.settings.get("retrieval_top_k", 8))
        for index in ordered:
            if len(matches) >= top_k or scores[index] <= 0:
                break
            candidate = sorted([*matches, index])
            entries = [older[item] for item in candidate] + selected
            if self._count(request, _combine("", entries)) <= limit:
                matches = candidate
        view = self._view(request, limit, "", [older[index] for index in matches] + selected)
        view.extra.update(
            search_method="bm25",
            retrieval_top_k=top_k,
            indexed_turns=len(older),
            memory_turns=len(older) + sum(map(len, groups[pivot:])),
            retrieval_results=[
                {"turn_id": older[index][0], "score": scores[index]} for index in matches
            ],
            retrieval_seconds=perf_counter() - start,
        )
        return view


class ExtractiveCompression(ContextManager):
    def __init__(self, settings, backend):
        super().__init__(settings, backend)
        self._compress = lru_cache(maxsize=16384)(self._compress_text)
        self._compressor = None

    def _compress_text(self, text):
        if not text.strip():
            return ""
        if self._compressor is None:
            from llmlingua import PromptCompressor

            self._compressor = PromptCompressor(
                model_name=self.settings.get("llmlingua_model", COMPRESSOR_ID),
                model_config={
                    "revision": self.settings.get("llmlingua_revision", COMPRESSOR_REVISION),
                    "trust_remote_code": False,
                },
                use_llmlingua2=True,
                device_map=self.settings.get("llmlingua_device", "cpu"),
            )
        result = self._compressor.compress_prompt_llmlingua2(
            [text], rate=self.settings.get("compression_rate", 0.5),
            force_tokens=["\n", ".", "?", "[", "]"], force_reserve_digit=True,
        )
        return result["compressed_prompt"]

    def render(self, memory, history, request, budget):
        start = perf_counter()
        originals = _round_entries(history)
        groups = [
            [(key, self._compress(text)) for key, text in round_entries]
            for round_entries in originals
        ]
        view = self._fit_recent(request, self._limit(request, budget), "", groups)
        active_ids = set(view.turn_ids)
        active_originals = [(key, text) for key, text in _entries(originals) if key in active_ids]
        compressed = dict(_entries(groups))
        changed = {key for key, text in active_originals if compressed[key] != text}
        original_tokens = self.backend.count_text(_combine("", active_originals))
        compressed_tokens = self.backend.count_text(view.text)
        view.extra.update(
            compression_model=self.settings.get("llmlingua_model", COMPRESSOR_ID),
            compression_revision=self.settings.get("llmlingua_revision", COMPRESSOR_REVISION),
            original_tokens=original_tokens,
            compressed_tokens=compressed_tokens,
            compression_ratio=original_tokens / compressed_tokens if compressed_tokens else None,
            compression_seconds=perf_counter() - start,
            compressed_turn_ids=[key for key in view.turn_ids if key in changed],
        )
        view.turn_ids = [key for key in view.turn_ids if key not in changed]
        return view


CONTEXTS = {
    "full_history": FullHistory,
    "sliding_window": SlidingWindow,
    **dict.fromkeys(NO_HISTORY_CONTEXTS, NoHistory),
    "recursive_summary": RecursiveSummary,
    "retrieval_memory": RetrievalMemory,
    "retrieval": RetrievalMemory,
    "extractive_compression": ExtractiveCompression,
    "llmlingua2": ExtractiveCompression,
}


def make_context(name: str, settings: dict, backend: Backend) -> ContextManager:
    return CONTEXTS[name](settings, backend)
