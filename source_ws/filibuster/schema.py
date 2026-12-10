import hashlib
import json
import re
from dataclasses import asdict, dataclass, field


TEX_BACKSLASH = re.compile(
    r"(?<!\\)(\\+)(?=(?:frac|dfrac|tfrac|sqrt|cdot|times|begin|end|left|right|text|boxed|"
    r"pi|theta|infty|pm|mp|cup|cap|sin|cos|tan|log|ln|neq|leq|geq|quad|overline|"
    r"binom|arctan|arcsin|arccos|alpha|beta|gamma|lambda|sum|int)\b)"
)
ANSWER_FIRST = re.compile(r'\{\s*"answer"\s*:\s*')
UNPAIRED_SURROGATE = re.compile(r"[\ud800-\udfff]")
DEBATE_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string", "minLength": 1, "maxLength": 160},
        "reasoning": {"type": "string", "maxLength": 220},
        "evidence": {"type": "array", "items": {"type": "string", "maxLength": 180}, "maxItems": 2},
    },
    "required": ["answer", "reasoning", "evidence"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class Evidence:
    id: str
    text: str
    owner: int | None = None
    relevant: bool | None = None


@dataclass(frozen=True)
class Sample:
    id: str
    dataset: str
    question: str
    answers: list[str]
    evidence: list[Evidence] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    public_context: str = ""

    def inputs(self, agent: int | None) -> str:
        sources = [
            f"[{item.id}] {item.text}" for item in self.evidence
            if agent is None or item.owner in (None, agent)
        ]
        return "\n".join(filter(None, [self.public_context, *sources]))


@dataclass(frozen=True)
class Request:
    system: str
    prompt: str
    seed: int
    max_tokens: int
    temperature: float
    top_p: float
    thinking: bool = False
    context_overflow: int | None = None
    structured_json: bool = False
    recall_json: bool = False


@dataclass(frozen=True)
class Generation:
    text: str
    input_tokens: int
    output_tokens: int
    finish_reason: str
    wall_seconds: float = 0.0
    extra: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Turn:
    agent: int
    round: int
    answer: str
    reasoning: str = ""
    evidence: list[str] = field(default_factory=list)
    counterarguments: list[str] = field(default_factory=list)
    revision_reason: str = ""
    confidence: float | None = None
    raw: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    finish_reason: str = ""
    wall_seconds: float = 0.0
    parsed: bool = False
    extras: dict = field(default_factory=dict)

    def public_text(self) -> str:
        return "\n".join(filter(None, [
            f"Agent {self.agent + 1} (round {self.round})",
            f"Answer: {self.answer}" if self.answer else "",
            f"Reasoning: {self.reasoning}" if self.reasoning else "",
            "Evidence: " + " | ".join(self.evidence) if self.evidence else "",
            "Counterarguments: " + " | ".join(self.counterarguments) if self.counterarguments else "",
            f"Revision: {self.revision_reason}" if self.revision_reason else "",
            f"Unstructured response: {self.raw}" if not self.parsed and self.raw else "",
        ]))


def stable_id(*parts) -> str:
    packed = json.dumps(parts, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(packed.encode()).hexdigest()


def seed_for(*parts) -> int:
    return int(stable_id(*parts)[:8], 16) % (2**31 - 1)


def json_object(text: str) -> dict:
    # Find a complete object inside optional Markdown framing or generation boilerplate.
    start = text.find("{")
    if start < 0:
        return {}
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text[start:]):
        try:
            value, _ = decoder.raw_decode(text[start + match.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and ("answer" in value or "recalled" in value):
            return value
    return {}


def strings(value) -> list[str]:
    return [str(item).strip() for item in value if isinstance(item, str) and item.strip()] if isinstance(value, list) else []


def unicode_text(text: str) -> str:
    # The JSON decoder joins valid escaped pairs, but leaves isolated surrogates as invalid UTF-8.
    return UNPAIRED_SURROGATE.sub("\ufffd", text)


def structured_answer(text: str) -> dict:
    # The guarded run measures a complete response against the declared schema.
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return {}
    if (isinstance(data, dict) and set(data) == set(DEBATE_RESPONSE_SCHEMA["required"])
            and isinstance(data["answer"], str) and isinstance(data["reasoning"], str)
            and isinstance(data["evidence"], list) and all(isinstance(item, str) for item in data["evidence"])):
        return data
    return {}


def answer_text(raw: str) -> str:
    return raw.rsplit("</think>", 1)[-1].rsplit("<channel|>", 1)[-1]


def escape_latex(text: str) -> str:
    return TEX_BACKSLASH.sub(lambda match: match[0] + ("\\" if len(match[0]) % 2 else ""), text)


def answer_prefix(raw: str) -> str:
    text = answer_text(raw)
    start = text.find("{")
    key = ANSWER_FIRST.match(text, start) if start >= 0 else None
    if not key:
        return ""
    tail = escape_latex(text[key.end():])
    try:
        value, end = json.JSONDecoder().raw_decode(tail)
    except json.JSONDecodeError:
        return ""
    rest = tail[end:].lstrip()
    if (rest and rest[0] not in ",}") or type(value) not in (str, int, float):
        return ""
    if not isinstance(value, str) and not rest:
        return ""
    return unicode_text(str(value).strip())


def parse_turn(agent: int, round_index: int, generation: Generation, *, recover_first_answer=False, repair_latex=True) -> Turn:
    raw = unicode_text(generation.text)
    response = answer_text(raw)
    repaired = escape_latex(response) if repair_latex else response
    data = json_object(repaired) if repair_latex else structured_answer(repaired)
    confidence = data.get("confidence")
    valid_confidence = isinstance(confidence, (int, float)) and not isinstance(confidence, bool) and 0 <= confidence <= 1
    answer = data.get("answer", "")
    extraction = "json" if answer else "none"
    if not data and response:
        explicit_answer = re.search(r'^\s*(?:final answer|answer)\s*:\s*(.+)$', response, re.I | re.M)
        answer = explicit_answer[1] if explicit_answer else ""
        extraction = "labelled_line" if answer else "none"
        if not answer and recover_first_answer and generation.finish_reason == "length":
            answer = answer_prefix(generation.text)
            extraction = "truncated_first_field" if answer else "none"
    parsed_fields = {
        "answer": str(answer).strip() if isinstance(answer, (str, int, float)) else "",
        "reasoning": str(data.get("reasoning") or ""),
        "evidence": strings(data.get("evidence")),
        "counterarguments": strings(data.get("counterarguments")),
        "revision_reason": str(data.get("revision_reason") or ""),
    }
    fields = {name: [unicode_text(item) for item in value] if isinstance(value, list) else unicode_text(value)
              for name, value in parsed_fields.items()}
    return Turn(
        agent=agent, round=round_index, **fields,
        confidence=confidence if valid_confidence else None,
        raw=raw, input_tokens=generation.input_tokens, output_tokens=generation.output_tokens,
        finish_reason=generation.finish_reason, wall_seconds=generation.wall_seconds,
        parsed=bool(data), extras={
            **generation.extra,
            "answer_extraction": extraction,
            **({"latex_escape_repaired": True} if data and repaired != response else {}),
            **({"unicode_repaired": True} if fields != parsed_fields or raw != generation.text else {}),
        },
    )


def parse_job_turn(job: dict, agent: int, round_index: int, generation: Generation) -> Turn:
    return parse_turn(
        agent, round_index, generation,
        recover_first_answer=job["generation"].get("answer_policy") == "first_field_on_length",
        repair_latex=not job["generation"].get("structured_json", False),
    )
