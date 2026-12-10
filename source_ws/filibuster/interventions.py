import re
from dataclasses import asdict, replace
from time import perf_counter

from .evaluation import strip_citation_labels
from .information import canonical, claim_fragments, contains, visible_text
from .metrics import round_metrics, text_tokens
from .prompts import ACTIONS, make_request, render_request, with_history
from .schema import Turn, stable_id


REPLAY_ARMS = ("practical_replay", "placebo_replay")
STANCE = re.compile(
    r"\b(?:(?:final |correct |best |our |my )?(?:answer|choice|option|verdict)\s*(?:is\b|:)"
    r"|(?:i|we|they)\s+(?:choose|chose|pick|picked|agree|disagree|vote|voted|conclude|prefer)"
    r"|(?:the\s+)?(?:majority|group|consensus)\s+(?:prefers|believes|agrees|chose|chooses|is)"
    r"|(?:agent|participant|debater|speaker)\s+[\w-]+\s+(?:said|says|chose|chooses|agrees|claimed|argued))",
    re.I,
)


def ranked_evidence(sample, history, visible_ids, visible="", strategy="retrieval"):
    query = text_tokens(sample.question)
    source_labels = {source.id.casefold() for source in sample.evidence}
    visible_ids = set(visible_ids)
    shown = visible_text(visible, source_labels)
    seen = set()
    scored = []
    observed_answers = {
        canonical(turn.answer) for turns in history for turn in turns
        if turn.answer and canonical(turn.answer)
    }
    for turns in history:
        for turn in turns:
            turn_id = f"{turn.round}:{turn.agent}"
            for text in turn.evidence:
                for claim in claim_fragments(text):
                    norm = canonical(strip_citation_labels(claim, source_labels))
                    if (not norm or norm in seen or norm in observed_answers or STANCE.search(claim)
                            or claim.strip().casefold() in source_labels):
                        continue
                    seen.add(norm)
                    relevance = len(query & text_tokens(claim))
                    lost = turn_id not in visible_ids and not contains(shown, norm)
                    priority = (relevance, lost, -turn.round) if strategy == "relevance" else (lost, relevance, -turn.round)
                    if strategy == "recent":
                        priority = (turn.round, relevance)
                    scored.append((priority, claim, turn_id))
    return [(claim, turn_id) for _, claim, turn_id in sorted(scored, key=lambda item: item[0], reverse=True)]


def replay_excerpts(backend, claims, budget):
    blocks = []
    origins = []
    for claim, origin in claims:
        block = "- " + claim
        candidate = "\n".join([*blocks, block])
        if backend.count_text(candidate) <= budget:
            blocks.append(block)
            origins.append(origin)
    return "\n".join(blocks), origins


def placebo_text(backend, token_count):
    material = "- Catalog labels: linen, ceramic, willow, graphite, amber, atlas, velvet, folder.\n"
    enough = token_count // max(1, backend.count_text(material)) + 2
    return backend.clip(material * enough, token_count)


def replay_pair(sample, agent, round_index, injection, job, context, backend, memory, history, budget):
    placebo = placebo_text(backend, backend.count_text(injection))
    requests = {
        action: make_request(sample, agent, round_index, job, instruction=ACTIONS[action], injection=text)
        for action, text in zip(REPLAY_ARMS, (injection, placebo))
    }
    reference = requests["practical_replay"]
    limit = min(budget, backend.max_model_len - reference.max_tokens)
    render_budget = limit
    while True:
        view = context.render(memory, history, reference, render_budget)
        alternate = backend.count(with_history(requests["placebo_replay"], view.text))
        counts = dict(zip(REPLAY_ARMS, (view.extra["input_tokens"], alternate)))
        excess = max(counts.values()) - limit
        if excess <= 0 or view.extra["over_budget"] or not view.text:
            break
        render_budget -= excess

    # Both replay arms share the exact rendered memory. If either cannot fit,
    # mark the pair unavailable under this context policy.
    paired_overflow = excess > 0
    background_id = stable_id(view.text)
    views = {
        action: replace(view, extra={
            **view.extra, "input_tokens": count, "input_budget": limit,
            "over_budget": paired_overflow, "background_id": background_id,
        })
        for action, count in counts.items()
    }
    return requests, views, placebo


def fork_requests(sample, history, memory, job, context, backend, budget):
    round_index = history[-1][0].round + 1
    options = job["interventions"]
    actions = options["actions"]
    source_labels = {source.id.casefold() for source in sample.evidence}
    oracle_sources = [source for source in sample.evidence if source.relevant is True]
    oracle_pool = "gold_support"
    if sample.dataset == "hiddenbench":
        oracle_sources = [source for source in sample.evidence if source.owner is not None]
        oracle_pool = "hiddenbench_private_pool"

    for agent in range(job["debate"]["num_agents"]):
        ordinary = make_request(sample, agent, round_index, job)
        view = context.render(memory, history, ordinary, budget)
        started = perf_counter()
        injection, origins = "", []
        if set(actions) & {*REPLAY_ARMS, "independent"}:
            ranked = ranked_evidence(sample, history, view.turn_ids, view.text, options.get("selection", "retrieval"))
            injection, origins = replay_excerpts(backend, ranked, options["evidence_tokens"])
        retrieval_seconds = perf_counter() - started
        pairs, pair_views, placebo = ({}, {}, "")
        if set(actions) & set(REPLAY_ARMS):
            pairs, pair_views, placebo = replay_pair(
                sample, agent, round_index, injection, job, context, backend, memory, history, budget,
            )
        for action in actions:
            text, source_ids = "", []
            cap = options["evidence_tokens"]
            if action == "continue":
                request, rendered = ordinary, view
            elif action in REPLAY_ARMS:
                request, rendered = pairs[action], pair_views[action]
                text, source_ids = (injection, origins) if action == "practical_replay" else (placebo, [])
            else:
                if action == "oracle_replay" and not oracle_sources:
                    continue
                if action == "oracle_replay":
                    oracle_claims = [
                        (f"[{source.id}] {sentence}", source.id)
                        for source in oracle_sources for sentence in (claim_fragments(source.text) or [source.text])
                    ]
                    text, source_ids = replay_excerpts(backend, oracle_claims, cap)
                if action == "independent":
                    text, source_ids = injection, origins
                request = make_request(
                    sample, agent, round_index, job, instruction=ACTIONS[action],
                    injection=text, history=action != "independent",
                )
                rendered = (
                    context.render(context.initial(), [], request, budget)
                    if action == "independent" else context.render(memory, history, request, budget)
                )
            restored = []
            if action == "practical_replay" and text:
                available = visible_text(sample.inputs(agent) + "\n" + rendered.text, source_labels)
                restored = [
                    claim for part in text.split("\n- ")
                    if (claim := canonical(strip_citation_labels(part.removeprefix("- "), source_labels)))
                    and not contains(available, claim)
                ]
            yield action, agent, render_request(request, rendered), {
                "source_ids": source_ids, "injection": text, "injection_tokens": backend.count_text(text),
                "restored_claims": restored,
                "oracle_pool": oracle_pool if action == "oracle_replay" else None,
                "selection_seconds": retrieval_seconds if action in (*REPLAY_ARMS, "independent") else 0.0,
                "view": {**rendered.extra, "turn_ids": rendered.turn_ids},
            }


def intervention_metrics(sample, before, turns: list[Turn], extra, job):
    result = round_metrics(sample, turns)
    return {
        "metrics": {
            **result, "before_correct": before["correct"], "utility": int(result["correct"]) - int(before["correct"]),
            "before_execution_failed": bool(before.get("overflow_calls") or before.get("generation_error_calls")),
            "added_generation_budget": len(turns) * job["generation"]["max_new_tokens"],
            "replay_available": any(record.get("injection") for record in extra),
            "injection_tokens": sum(record.get("injection_tokens", 0) for record in extra),
            "restored_claims": sum(len(record.get("restored_claims", [])) for record in extra),
            "selection_seconds": sum(record.get("selection_seconds", 0.0) for record in extra),
            "oracle_pool": next((record["oracle_pool"] for record in extra if record.get("oracle_pool")), None),
        },
        "turns": [asdict(turn) for turn in turns], "intervention": extra,
    }
