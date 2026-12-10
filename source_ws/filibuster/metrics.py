from itertools import combinations
from math import log2
import re

from .evaluation import answer_key, answers_equivalent, musique_support_score, score, strip_citation_labels


def tally(sample, turns):
    groups = []
    for turn in turns:
        key = answer_key(sample, turn.answer)
        if not key:
            continue
        matching = next((group for group in groups if key == group[0] or answers_equivalent(sample, turn.answer, group[1])), None)
        if matching is None:
            groups.append([key, turn.answer, 1])
        else:
            matching[2] += 1
    if not groups:
        return "", 0, False, 0.0
    ranked = sorted(groups, key=lambda group: -group[2])
    plurality = ranked[0][2]
    tied = len(ranked) > 1 and ranked[1][2] == plurality
    shares = [group[2] / len(turns) for group in groups]
    missing = (len(turns) - sum(group[2] for group in groups)) / len(turns)
    if missing > 0:
        shares.append(missing)
    return ranked[0][1], plurality, tied, -sum(share * log2(share) for share in shares)


def text_tokens(text):
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def jaccard_mean(sets):
    scores = [len(a & b) / len(a | b) for a, b in combinations(sets, 2) if a or b]
    return sum(scores) / len(scores) if scores else None


def call_metrics(calls):
    details = [getattr(call, "extra", getattr(call, "extras", {})) for call in calls]
    fresh = [detail for detail in details if not detail.get("cached")]
    return {
        "input_tokens": sum(call.input_tokens for call in calls),
        "output_tokens": sum(call.output_tokens for call in calls),
        "model_calls": len(calls),
        "submitted_model_calls": sum(call.finish_reason != "context_overflow" for call in calls),
        "cached_calls": len(details) - len(fresh),
        "prefix_cached_input_tokens": sum(detail.get("cached_input_tokens", 0) for detail in fresh),
        "prefill_tokens_per_second": mean_present(detail.get("prefill_tokens_per_second") for detail in fresh),
        "decode_tokens_per_second": mean_present(detail.get("decode_tokens_per_second") for detail in fresh),
        "wall_seconds": sum(call.wall_seconds for call in calls),
        "overflow_calls": sum(call.finish_reason == "context_overflow" for call in calls),
        "generation_error_calls": sum(call.finish_reason in ("generation_error", "error", "abort") for call in calls),
        "truncated_calls": sum(call.finish_reason == "length" for call in calls),
    }


def mean_present(values):
    present = [value for value in values if value is not None]
    return sum(present) / len(present) if present else None


def round_metrics(sample, turns, summary=None, earlier=None):
    answer, plurality, tied, entropy = tally(sample, turns)
    grade = score(sample, answer)
    correctness = [bool(score(sample, turn.answer)["correct"]) if turn.answer else False for turn in turns]
    confidence = [turn.confidence for turn in turns if turn.confidence is not None]
    consensus = plurality == len(turns)
    previous_right = earlier["correct"] if earlier else None
    right = bool(grade["correct"])
    streak = (earlier.get("wrong_streak", 0) if earlier else 0) + 1 if not right else 0
    rationale_overlap = jaccard_mean([text_tokens(turn.reasoning) for turn in turns])
    source_ids = {source.id.casefold() for source in sample.evidence}
    costs = call_metrics(turns + ([summary] if summary is not None else []))
    costs["memory_update_seconds"] = summary.wall_seconds if summary and not summary.extra.get("cached") else 0.0
    costs["memory_update_calls"] = int(summary is not None)
    result = {
        **grade, **costs, "answer": answer, "tie": tied, "agreement": plurality / len(turns),
        "entropy": entropy, "confidence": sum(confidence) / len(confidence) if confidence else None,
        "confidence_n": len(confidence), "consensus": consensus, "wrong_consensus": consensus and not right,
        "agent_correct": correctness, "n_agents": len(turns),
        "valid_answers": sum(bool(answer_key(sample, turn.answer)) for turn in turns),
        "parsed_answers": sum(turn.parsed for turn in turns), "parse_failures": sum(not turn.parsed for turn in turns),
        "recovered_answers": sum(turn.extras.get("answer_extraction") == "truncated_first_field" for turn in turns),
        "structured_evidence_answers": sum(turn.parsed and bool(turn.evidence) for turn in turns),
        "text_evidence_answers": sum(turn.parsed and any(
            claim.strip().casefold() not in source_ids and len(text_tokens(strip_citation_labels(claim, source_ids))) >= 2
            for claim in turn.evidence
        ) for turn in turns),
        "rationale_diversity": 1 - rationale_overlap if rationale_overlap is not None else None,
        "evidence_overlap": jaccard_mean([{entry.casefold() for entry in turn.evidence} for turn in turns]),
        "correct_to_wrong": bool(previous_right and not right) if earlier else None,
        "wrong_to_correct": bool(not previous_right and right) if earlier else None,
        "error_persistence": bool(not previous_right and not right) if earlier else None,
        "was_correct": previous_right, "wrong_streak": streak,
        "time_to_recovery": earlier["wrong_streak"] if earlier and not previous_right and right else None,
        "prior_correct_minority": earlier["correct_minority"] if earlier else None,
        "correct_minority_survives": (
            any(old and new for old, new in zip(earlier["agent_correct"], correctness))
            if earlier and earlier["correct_minority"] else None
        ),
        "correct_minority": 0 < sum(correctness) < len(turns) / 2,
    }
    result.update(musique_support_score(sample, [claim for turn in turns for claim in turn.evidence]))
    for name in ("input_tokens", "output_tokens", "model_calls", "cached_calls", "submitted_model_calls"):
        result[f"cumulative_{name}"] = costs[name] + (earlier.get(f"cumulative_{name}", 0) if earlier else 0)
    return result
