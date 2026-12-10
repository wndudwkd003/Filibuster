"""Held-out fixed-state interventions and routing, for the isolated review runner."""

from collections import defaultdict
from dataclasses import asdict, replace
from itertools import islice
from time import perf_counter

from .engine import Experiment, job_labels, turns_in
from .contexts import make_context
from .information import canonical, contains
from .interventions import STANCE
from .metrics import call_metrics, round_metrics
from .prompts import DEBATE, make_request
from .schema import parse_job_turn, stable_id
from .selective_evidence import selective_claims, source_claims, turn_claims
from .store import write_jsonl

FACTOR_ARMS = tuple(f"{stratum}_{evidence}_{votes}" for stratum in ("absent", "present")
                    for evidence in ("restore", "placebo") for votes in ("shown", "masked"))
ROUTING_ARMS = ("continue", "restore", "independent", "request", "structured_exchange",
                "random_action", "adaptive", "adaptive_no_restore", "stop")
NEUTRAL = "Catalog entries: clay, oak, glass, slate, linen, chalk. "
COMMON_TASK = "Solve the original question using the supplied material. The two experimental fields may contain neutral filler. Ignore filler. Evaluate facts directly and provide your judgment."


class PartitionStore:
    """An item view over the same transactional checkpoint database."""
    def __init__(self, store, items):
        self.store = store
        self.path = store.path
        self.items = set(items)

    def steps(self, kind, step):
        return {item: value for item, value in self.store.steps(kind, step).items() if item in self.items}

    def write(self, kind, step, records):
        self.store.write(kind, step, records)


def partitions(items, size):
    iterator = iter(items)
    while group := list(islice(iterator, size)):
        yield group


def pack_lines(backend, lines, budget):
    selected = []
    for line in lines:
        candidate = "\n".join([*selected, line])
        if backend.count_text(candidate) <= budget:
            selected.append(line)
    return selected


def public_evidence(history):
    """Only the words in previously public messages; no private-material lookup."""
    answers = {canonical(turn.answer) for group in history for turn in group if turn.answer}
    seen = set()
    result = []
    for group in history:
        for turn in group:
            for claim in turn.evidence:
                key = canonical(claim)
                if not key or key in seen or key in answers or STANCE.search(claim) or len(key.split()) < 3:
                    continue
                seen.add(key)
                result.append((claim, turn.round, turn.agent))
    return result


def is_present(text, passage):
    return contains(f" {canonical(passage)} ", canonical(text))


def verified_public(sample, agent, history):
    # Diagnostic only. Even for the owner, a citation without the actual words is insufficient.
    by_turn = {f"{turn.round}:{turn.agent}": turn.public_text() for group in history for turn in group}
    return [claim for claim in selective_claims(sample, agent, history, len(history), 512)
            if claim.turn_id in by_turn and is_present(claim.text, by_turn[claim.turn_id])
            and not STANCE.search(claim.text)]


def factor_state(sample, agent, history, job, backend, window):
    base_request = make_request(sample, agent, history[-1][0].round + 1, job)
    view = window.render(window.initial(), history, base_request, job["context_settings"]["budget"])
    claims = verified_public(sample, agent, history)
    # Use only verified words genuinely present in the unmodified sliding-window input.
    recent = [claim for claim in claims if is_present(claim.text, view.text)]
    fact_lines = pack_lines(backend, (claim.target() for claim in recent), job["context_settings"]["history_tokens"])
    background = "\n".join(fact_lines)
    fixed = sample.inputs(agent) + "\n" + background
    raw = sample.inputs(agent) + "\n" + view.text
    missing = [claim for claim in claims
               if not is_present(claim.text, raw) and not is_present(claim.text, fixed)]
    present = [claim for claim in claims if is_present(claim.text, raw) and is_present(claim.text, fixed)]

    def select(candidates):
        # Preserve complete claims. The stable ordering is established by selective_claims.
        cap = job["interventions"]["evidence_tokens"]
        return next((claim for claim in candidates if backend.count_text(claim.target()) <= cap), None)

    return background, select(missing), select(present), view.turn_ids


def neutral(backend, text):
    size = backend.count_text(text) if text else 0
    if not size:
        return ""
    return backend.clip(NEUTRAL * (size // max(1, backend.count_text(NEUTRAL)) + 2), size)


def matched_requests(backend, builders, budget):
    """Match the full chat-template length, padding only neutral text."""
    initial = {key: build("") for key, build in builders.items()}
    lengths = {key: backend.count(req) for key, req in initial.items()}
    floor = max(lengths.values())
    options = {}
    for key, build in builders.items():
        need = floor - lengths[key]
        candidates = {}
        # A single extra filler word often provides one token; check on the actual tokenizer.
        for words in range(max(0, need - 3), need + 12):
            request = build(" filler" * words)
            n = backend.count(request)
            candidates.setdefault(n, request)
        candidates.setdefault(lengths[key], initial[key])
        options[key] = candidates
    common = set.intersection(*(set(candidates) for candidates in options.values()))
    common = [size for size in common if size >= floor]
    target = min(common) if common else floor
    requests = {}
    counts = {}
    for key, candidates in options.items():
        size = min(candidates, key=lambda n: (abs(n-target), n))
        request = candidates[size]
        limit = min(budget, backend.max_model_len - request.max_tokens)
        if size > limit:
            request = replace(request, context_overflow=size)
        requests[key] = request
        counts[key] = size
    return requests, counts, len(set(counts.values())) == 1


def factor_requests(sample, history, job, backend, window):
    requests, audit = {}, {}
    step = history[-1][0].round + 1
    prior_votes = "\n".join(f"Speaker {turn.agent + 1}: {turn.answer}" for turn in history[-1])
    hidden_votes = neutral(backend, prior_votes)
    states = {agent: factor_state(sample, agent, history, job, backend, window)
              for agent in range(job["debate"]["num_agents"])}
    has_absent = any(state[1] is not None for state in states.values())
    for agent, (background, absent, present, turn_ids) in states.items():
        builders, details = {}, {}
        for stratum, claim in (("absent", absent), ("present", absent if has_absent else present)):
            evidence = claim.target() if claim else ""
            placebo = neutral(backend, evidence)
            preincluded = evidence if stratum == "present" and absent else placebo if absent else ""
            facts = background + "\nPrior evidence slot:\n" + preincluded
            for ev, text in (("restore", evidence), ("placebo", placebo)):
                for vis, vote in (("shown", prior_votes), ("masked", hidden_votes)):
                    arm = f"{stratum}_{ev}_{vis}"
                    content = f"Previously public verified facts:\n{facts}\n\nEvidence field:\n{text}\n\nPrevious choices field:\n{vote}\n\nLength matching field:"
                    builders[arm] = lambda padding, content=content: make_request(
                        sample, agent, step, job, instruction=COMMON_TASK,
                        history=False, injection=content + padding, seed_namespace="factorial")
                    details[arm] = {"agent": agent, "stratum": stratum, "eligible": claim is not None,
                                    "same_candidate": absent is not None, "preincluded": bool(absent and stratum == "present"),
                                    "candidate": asdict(claim) if claim else None, "background_id": stable_id(facts),
                                    "background_text": facts, "raw_visible_turn_ids": turn_ids,
                                    "evidence_tokens": backend.count_text(text), "prior_votes_exposed": vis == "shown",
                                    "restored": ev == "restore"}
        outputs, counts, exact = matched_requests(backend, builders, job["context_settings"]["budget"])
        for arm, request in outputs.items():
            requests[arm, agent] = request
            audit[arm, agent] = {**details[arm], "input_tokens": counts[arm], "length_matched": exact}
    return requests, audit


def route_action(history, sample, backend, window, job, *, use_restore=True):
    """Predeclared rule; no sample answers, labels, or other agents' private text."""
    evidence = public_evidence(history)
    public_sample = replace(sample, answers=[], metadata={}, evidence=[source for source in sample.evidence if source.owner is None])
    agent_view = window.render(window.initial(), history, make_request(public_sample, 0, history[-1][0].round + 1, job),
                               job["context_settings"]["budget"])
    recent_rounds = {turn.round for group in history[-2:] for turn in group}
    missing = [text for text, _, _ in evidence if not is_present(text, agent_view.text + "\n" + public_sample.inputs(0))]
    choices = [canonical(turn.answer) for turn in history[-1] if turn.answer]
    stable = len(choices) == job["debate"]["num_agents"] and len(set(choices)) == 1
    new_claims = sum(round_id in recent_rounds for _, round_id, _ in evidence)
    if use_restore and missing:
        action = "restore"
    elif sample.dataset == "hiddenbench" and new_claims == 0:
        action = "request"
    elif stable:
        action = "independent"
    else:
        action = "continue"
    return action, {"public_claims": len(evidence), "missing_public_claims": len(missing),
                    "new_public_claims_last_two": new_claims, "unanimous": stable}


def route_requests(sample, history, job, backend, window, action):
    step = history[-1][0].round + 1
    requests = {}
    instructions = {
        "continue": DEBATE,
        "restore": DEBATE + " Reconsider the extracted past evidence.",
        "independent": "Solve independently from the source material and factual excerpts.",
        "request": "Share a relevant fact from your own supplied material that has not already been stated, and give your current answer.",
        "exchange": "Share one or two relevant facts, and identify a reason the leading answer could be wrong.",
        "decide": "Integrate the strongest evidence and remaining uncertainty, then give your final answer.",
    }
    ledger = public_evidence(history)
    for agent in range(job["debate"]["num_agents"]):
        ordinary = make_request(sample, agent, step, job, instruction=instructions[action], seed_namespace="routed",
                                history=action != "independent")
        view = window.render(window.initial(), history, ordinary, job["context_settings"]["budget"])
        source = sample.inputs(agent) + "\n" + (view.text if action != "independent" else "")
        extra = ""
        if action in ("restore", "independent"):
            ranked = sorted(ledger, key=lambda row: (
                -len(set(canonical(row[0]).split()) & set(canonical(sample.question).split())), row[1], row[2]))
            extra = "\n".join(pack_lines(backend, (text for text, _, _ in ranked if not is_present(text, source)),
                                         job["interventions"]["evidence_tokens"]))
        raw_history = view.text if action != "independent" else ""
        content = f"Public discussion:\n{raw_history}\n\nExtracted evidence:\n{extra}\n\nLength matching field:"
        requests[agent] = lambda padding, agent=agent, content=content: make_request(
            sample, agent, step, job, instruction=instructions[action] + " Ignore neutral length-matching filler.",
            history=False, injection=content + padding, seed_namespace="routed",
        )
    return requests


def metrics_with_before(sample, turns, before):
    metrics = round_metrics(sample, turns)
    metrics.update(before_correct=before["correct"], utility=int(metrics["correct"]) - int(before["correct"]),
                   before_execution_failed=bool(before.get("overflow_calls") or before.get("generation_error_calls")))
    return metrics


def factorial(sample, history, before, job, backend, window):
    started = perf_counter()
    requests, audit = factor_requests(sample, history, job, backend, window)
    selection_seconds = perf_counter() - started
    grouped = defaultdict(list)
    for key, generation in zip(requests, backend.generate(list(requests.values()), phase="interventions_bounded"), strict=True):
        arm, agent = key
        grouped[arm].append(parse_job_turn(job, agent, history[-1][0].round + 1, generation))
    results = {}
    for arm, turns in grouped.items():
        rows = [audit[arm, agent] for agent in range(len(turns))]
        available = sum(row["eligible"] for row in rows)
        metrics = metrics_with_before(sample, turns, before)
        metrics.update(eligible_agents=available, same_candidate_agents=sum(row["same_candidate"] for row in rows),
                       eligible_agent_mask=",".join(str(row["agent"]) for row in rows if row["eligible"]),
                       length_matched=all(row["length_matched"] for row in rows),
                       replay_available=available > 0, injection_tokens=sum(
                           row["evidence_tokens"] for row in rows),
                       added_generation_budget=len(turns) * job["generation"]["max_new_tokens"],
                       selection_seconds=selection_seconds, restored_claims=available if "_restore_" in arm else 0)
        results[arm] = {"metrics": metrics, "turns": [asdict(t) for t in turns], "intervention": rows}
    return results


def routed(sample, history, before, job, backend, window):
    arms = [arm for arm in job["interventions"]["actions"] if arm != "stop"]
    tracks = {arm: list(history) for arm in arms}
    audits = defaultdict(list)
    all_turns = defaultdict(list)
    horizon = job["review"].get("horizon", 3)
    for wave in range(horizon):
        builders = {}
        actions = {}
        features = {}
        decision_times = {}
        started = perf_counter()
        for arm, prefix in tracks.items():
            decision_start = perf_counter()
            if arm in ("adaptive", "adaptive_no_restore"):
                action, features[arm] = route_action(prefix, sample, backend, window, job, use_restore=arm == "adaptive")
                if wave == horizon - 1:
                    action = "decide"
            elif arm == "structured_exchange":
                action = "exchange" if wave < horizon - 1 else "decide"
            elif arm == "random_action":
                choices = ("continue", "restore", "independent", "request")
                action = choices[int(stable_id("router-random", sample.id, job["seed"], wave)[:8], 16) % len(choices)]
            else:
                action = arm
            # All policies get a final inference pass over their own actual history.
            if wave == horizon - 1:
                action = "decide"
            actions[arm] = action
            decision_times[arm] = perf_counter() - decision_start
            for agent, builder in route_requests(sample, prefix, job, backend, window, action).items():
                builders[arm, agent] = builder
        requests, counts, exact = {}, {}, True
        for agent in range(job["debate"]["num_agents"]):
            group = {key: builder for key, builder in builders.items() if key[1] == agent}
            padded, measured, aligned = matched_requests(backend, group, job["context_settings"]["budget"])
            requests.update(padded)
            counts.update(measured)
            exact &= aligned
        prep = perf_counter() - started
        stage = defaultdict(list)
        for key, generation in zip(requests, backend.generate(list(requests.values()), phase="interventions_bounded"), strict=True):
            arm, agent = key
            turn = parse_job_turn(job, agent, history[-1][0].round + wave + 1, generation)
            stage[arm].append(turn)
        for arm, turns in stage.items():
            tracks[arm].append(turns)
            all_turns[arm].extend(turns)
            audits[arm].append({"wave": wave + 1, "action": actions[arm], "features": features.get(arm),
                                "length_matched": exact, "selection_seconds": prep / len(arms),
                                "decision_seconds": decision_times[arm],
                                "input_tokens": [counts[arm, agent] for agent in range(len(turns))],
                                "turns": [asdict(t) for t in turns]})
    result = {}
    for arm in arms:
        metrics = metrics_with_before(sample, tracks[arm][-1], before)
        metrics.update(call_metrics(all_turns[arm]))
        metrics.update(length_matched=all(row["length_matched"] for row in audits[arm]),
                       added_generation_budget=len(all_turns[arm]) * job["generation"]["max_new_tokens"],
                       selection_seconds=sum(row["selection_seconds"] for row in audits[arm]),
                       decision_seconds=sum(row["decision_seconds"] for row in audits[arm]))
        result[arm] = {"metrics": metrics, "turns": [asdict(t) for t in tracks[arm][-1]], "intervention": audits[arm]}
    if "stop" in job["interventions"]["actions"]:
        score = {**metrics_with_before(sample, history[-1], before), **call_metrics([]),
                 "added_generation_budget": 0, "selection_seconds": 0, "length_matched": True}
        result["stop"] = {"metrics": score, "turns": [], "intervention": []}
    return result


class ReviewerExperiment(Experiment):
    def _chunked(self, method, source=None, **kwargs):
        size = self.job.get("review_chunk", 4)
        for group in partitions(self.samples, size):
            if self.stopping():
                return False
            experiment = Experiment(self.job, [self.samples[key] for key in group], self.backend,
                                    PartitionStore(self.store, group), self.stopping, self.adaptation)
            current = getattr(experiment, method)
            if source is None:
                completed = current(**kwargs)
            else:
                completed = current(PartitionStore(source, group), **kwargs)
            if not completed:
                return False
        return True

    def debate(self):
        return self._chunked("debate")

    def observe(self, source, *, offline=False):
        return self._chunked("observe", source, offline=offline)

    def branch(self, source):
        kind = self.job.get("review", {}).get("kind")
        if kind not in ("factorial", "routing"):
            return super().branch(source)
        action = factorial if kind == "factorial" else routed
        window = make_context("sliding_window", self.job["context_settings"], self.backend)
        checkpoints = set(self.job["interventions"]["rounds"])
        histories = defaultdict(list)
        for step in range(max(checkpoints) + 1):
            fixed = source.steps("debate", step)
            for item in self.samples:
                histories[item].append(turns_in(fixed[item]))
            if step not in checkpoints:
                continue
            done = self.store.steps("branches", step)
            for item, sample in self.samples.items():
                if item in done:
                    continue
                if self.stopping():
                    return False
                result = action(sample, histories[item], fixed[item]["metrics"], self.job, self.backend, window)
                self.store.write("branches", step, {item: result})
        return True

    def export(self):
        super().export()
        if not self.disclosures:
            return
        audit = []
        for item, note in self.disclosures.items():
            sample = self.samples[item]
            source = next(e for e in sample.evidence if e.id == note.source_id)
            known = list(source_claims(source))
            matched = set()
            for step in range(note.first_round):
                record = self.store.read("debate", item, step)
                if not record:
                    continue
                for turn in turns_in(record):
                    if turn.agent == note.owner:
                        matched.update(claim.id for claim in known
                                       if any(is_present(claim.text, text) for text in turn_claims(turn)))
            audit.append({**job_labels(self.job), "item_id": item, "source_id": source.id, "owner": note.owner,
                          "disclosure_round": note.release_round, "note_tokens": note.note_tokens,
                          "sham_tokens": note.sham_tokens, "previously_public_exact": source.id in matched,
                          "previously_public_any_fragment": bool(matched), "previously_public_claim_ids": sorted(matched)})
        write_jsonl(self.store.path / "contexts/disclosure_audit.jsonl", audit)
