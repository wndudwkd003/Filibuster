from collections import defaultdict
from dataclasses import asdict, replace

from .benchmark import length_band
from .config import NO_HISTORY_CONTEXTS
from .contexts import audit_history, audit_view, cited_sources, make_context
from .disclosure import TimedDisclosure
from .interventions import fork_requests, intervention_metrics
from .metrics import mean_present, round_metrics
from .prompts import make_request, render_request
from .schema import Turn, parse_job_turn, seed_for
from .store import write_jsonl


def turns_in(record):
    return [Turn(**turn) for turn in record["turns"]]


def adapter_checkpoint(state):
    return state.get("checkpoint") if isinstance(state, dict) else state


def job_labels(job):
    return {
        key: job[key]
        for key in ("experiment", "job_id", "model", "dataset", "split", "context", "variant", "seed", "mode", "stage")
    }


class Experiment:
    def __init__(self, job, samples, backend, store, stopping, adaptation=None):
        self.job = job
        self.samples = {sample.id: sample for sample in samples}
        self.backend = backend
        self.store = store
        self.stopping = stopping
        self.adaptation = adaptation
        self.context = make_context(job["context"], job["context_settings"], backend)
        self.prompt_only = job["context"] in NO_HISTORY_CONTEXTS
        self.rounds = job["debate"]["max_rounds"]
        self.agents = range(job["debate"]["num_agents"])
        full = job["context"] == "full_history"
        self.budget = job["context_settings"]["full_budget" if full else "budget"]
        self.disclosures = {}
        if job.get("disclosure") is not None:
            settings = job["disclosure"]
            first, release = settings.get("first_round", 4), settings["release_round"]
            if (job["dataset"] != "hiddenbench" or job["mode"] != "debate" or adaptation
                    or job["interventions"].get("actions")):
                raise ValueError("Timed disclosure is available for HiddenBench online debate without forks or adaptation.")
            if not 1 <= first <= self.rounds or (release is not None and not first <= release <= self.rounds):
                raise ValueError("Timed disclosure rounds must be within the debate horizon and release cannot precede the control.")
            self.disclosures = {item: TimedDisclosure.prepare(sample, job, backend) for item, sample in self.samples.items()}

    def update_memories(self, records, histories, memories, time):
        requests = {}
        for item in records:
            sample = self.samples[item]
            request = make_request(sample, 0, time + 1, self.job)
            summary_request = self.context.update_request(
                memories[item], histories[item], replace(request, system="", prompt=sample.question, seed=seed_for(request.seed, "summary")),
            )
            if summary_request is not None:
                requests[item] = summary_request
        summaries = dict(zip(requests, self.backend.generate(list(requests.values()), reuse=False, phase="summary")))
        for item, record in records.items():
            summary = summaries.get(item)
            if summary is not None:
                source_ids = {source.id for source in self.samples[item].evidence}
                before = memories[item]
                new_turns = [
                    turn.public_text() for group in histories[item] for turn in group
                    if turn.round > before.get("summarized_through", -1)
                ]
                record["summary_references"] = {
                    "before": cited_sources("\n".join([before.get("summary", ""), *new_turns]), source_ids),
                    "after": cited_sources(summary.text, source_ids),
                }
            memories[item] = self.context.update(memories[item], histories[item], summary)
            record["memory"] = self.context.snapshot(memories[item])
            record["summary"] = asdict(summary) if summary else None
        return summaries

    def update_adapters(self, item, history, states, step):
        updates = []
        for agent in self.agents:
            key = str(agent)
            states[key], update = self.adaptation.update(self.samples[item], agent, history, states.get(key), step)
            if update is not None:
                updates.append(update)
        return updates

    def debate(self):
        histories = {item: [] for item in self.samples}
        memories = {item: self.context.initial() for item in self.samples}
        adapters = {item: {} for item in self.samples}
        earlier = {}
        for step in range(self.rounds + 1):
            saved = self.store.steps("debate", step)
            for item, record in saved.items():
                histories[item].append(turns_in(record))
                memories[item] = self.context.restore(record["memory"])
                adapters[item] = record.get("adapters", {})
                earlier[item] = record["metrics"]
            pending = [item for item in self.samples if item not in saved]
            if not pending:
                continue
            if self.stopping():
                return False

            keys, prompts = [], []
            records = {item: {"contexts": [], "turns": []} for item in pending}
            for item in pending:
                sample = self.samples[item]
                disclosure = self.disclosures.get(item)
                exposed_agents = []
                source_ids = {source.id for source in sample.evidence}
                render_history = step > 0 or self.prompt_only
                history_audit = audit_history(self.backend, histories[item], source_ids) if render_history else None
                for agent in self.agents:
                    injection = disclosure.exposure(step, agent)[1] if disclosure else ""
                    request = make_request(sample, agent, step, self.job, injection=injection)
                    if render_history:
                        view = self.context.render(memories[item], histories[item], request, self.budget)
                        request = render_request(request, view)
                        active = {"agent": agent, **audit_view(view, history_audit, source_ids)}
                        if self.adaptation:
                            active["adapter_checkpoint"] = adapter_checkpoint(adapters[item].get(str(agent)))
                        records[item]["contexts"].append(active)
                    if injection and request.context_overflow is None:
                        exposed_agents.append(agent)
                    keys.append((item, agent))
                    prompts.append(request)
                if disclosure:
                    records[item]["disclosure"] = disclosure.record(step, exposed_agents)
            longest = max((view["input_tokens"] for record in records.values() for view in record["contexts"]), default=0)
            depth = length_band(longest)
            phase = "initial" if step == 0 else f"debate_{depth}"
            if self.adaptation:
                generated = self.adaptation.generate(keys, prompts, adapters, phase)
            else:
                generated = self.backend.generate(prompts, reuse=step == 0, phase=phase, input_tokens_max=longest)
            batch = defaultdict(list)
            for (item, agent), generation in zip(keys, generated):
                batch[item].append(parse_job_turn(self.job, agent, step, generation))
            for item, turns in batch.items():
                histories[item].append(turns)
                records[item]["turns"] = [asdict(turn) for turn in turns]
            summaries = self.update_memories(records, histories, memories, step)
            for item, turns in batch.items():
                record = records[item]
                updates = []
                if self.adaptation:
                    updates = self.update_adapters(item, histories[item], adapters[item], step)
                    record["adapters"] = adapters[item]
                    record["adapter_updates"] = updates
                record["metrics"] = round_metrics(self.samples[item], turns, summaries.get(item), earlier.get(item))
                if self.adaptation:
                    record["metrics"]["adapter_update_seconds"] = sum(update.get("update_seconds", 0) for update in updates)
                views = record["contexts"]
                record["metrics"].update(
                    compression_ratio=mean_present(view.get("compression_ratio") for view in views),
                    retrieval_seconds=sum(view.get("retrieval_seconds", 0) for view in views),
                    compression_seconds=sum(view.get("compression_seconds", 0) for view in views),
                )
                if self.job.get("record_memory_costs"):
                    metrics = record["metrics"]
                    metrics.update(
                        source_history_tokens=mean_present(view["raw_history_tokens"] for view in views),
                        active_prompt_tokens=mean_present(view["input_tokens"] for view in views),
                        history_input_bytes=mean_present(view["history_input_bytes"] for view in views),
                        adaptation_target_tokens=sum(update.get("target_tokens", 0) for update in updates),
                        adaptation_gradient_tokens=sum(update.get("target_tokens", 0) * update.get("steps", 0) for update in updates),
                        state_bytes_written=sum(update.get("checkpoint_bytes", 0) for update in updates),
                    )
                    call_seconds = sum(metrics.get(key, 0) for key in (
                        "wall_seconds", "adapter_update_seconds", "retrieval_seconds", "compression_seconds",
                    ))
                    previous = earlier[item] or {}
                    metrics["cumulative_online_call_seconds"] = previous.get("cumulative_online_call_seconds", 0) + call_seconds
                earlier[item] = record["metrics"]
            self.store.write("debate", step, records)
        return True

    def _trackers(self):
        from .information import InformationTracker, NLIJudge

        settings = self.job["information"]
        judge = NLIJudge(**settings["nli"]) if settings.get("nli") else None
        return {item: InformationTracker(sample, judge=judge) for item, sample in self.samples.items()}

    def observe(self, source, *, offline=False):
        from .information import PROBE_INSTRUCTION, parse_probe

        settings = self.job["information"]
        tracking = offline or self.job["dataset"] in settings.get("datasets", [])
        if not tracking:
            return True
        if len(self.store.steps("information", self.rounds)) == len(self.samples):
            return True
        histories = {item: [] for item in self.samples}
        memories = {item: self.context.initial() for item in self.samples}
        trackers = self._trackers()
        replay_adapters = {item: {} for item in self.samples} if offline and self.adaptation else None
        anchor = settings.get("probe_target_round")
        fixed_targets = {}
        for step in range(self.rounds + 1):
            if self.stopping():
                return False
            fixed = source.steps("debate", step)
            saved = self.store.steps("information", step)
            records = {item: {} for item in self.samples}
            for item in records:
                histories[item].append(turns_in(fixed[item]))
            if offline:
                for item, prior in saved.items():
                    memories[item] = self.context.restore(prior["memory"])
                self.update_memories({item: rec for item, rec in records.items() if item not in saved}, histories, memories, step)
                if replay_adapters is not None:
                    for item, prior in saved.items():
                        replay_adapters[item] = prior["adapters"]
                    for item, record in records.items():
                        if item not in saved:
                            record["adapter_updates"] = self.update_adapters(item, histories[item], replay_adapters[item], step)
                            record["adapters"] = replay_adapters[item]
            else:
                for item in records:
                    memories[item] = self.context.restore(fixed[item]["memory"])

            probe_keys, probe_requests, probe_lengths, probe_audits = [], [], [], []
            probe_states = {}
            for item, record in records.items():
                sample = self.samples[item]
                disclosure = self.disclosures.get(item)
                previously_recorded = item in saved
                shown, stored = {}, {}
                source_ids = {source.id for source in sample.evidence}
                replay_trace = offline and not previously_recorded
                run_probe = not previously_recorded and step in settings.get("probe_rounds", [])
                audit_probe = run_probe and anchor is not None and step >= anchor
                if replay_trace or audit_probe:
                    history_audit = audit_history(self.backend, histories[item], source_ids)
                if replay_trace:
                    record["contexts"] = []
                if self.adaptation and run_probe:
                    probe_states[item] = replay_adapters[item] if replay_adapters is not None else fixed[item].get("adapters", {})
                for agent in self.agents:
                    injection = disclosure.exposure(step + 1, agent)[1] if disclosure else ""
                    ordinary = make_request(sample, agent, step + 1, self.job, injection=injection)
                    view = self.context.render(memories[item], histories[item], ordinary, self.budget)
                    active = render_request(ordinary, view)
                    shown[agent] = active.prompt if active.context_overflow is None else ""
                    stored[agent] = self.context.stored_text(memories[item], histories[item], view)
                    if replay_trace:
                        trace = {"agent": agent, **audit_view(view, history_audit, source_ids)}
                        if replay_adapters is not None:
                            trace["adapter_checkpoint"] = adapter_checkpoint(replay_adapters[item].get(str(agent)))
                        record["contexts"].append(trace)
                    if run_probe:
                        structured_probe = settings.get("structured_probe_json", False)
                        probe = make_request(
                            sample, agent, step + 1, self.job, instruction=PROBE_INSTRUCTION,
                            injection=injection,
                            response=('Return JSON only with key "recalled", an array of short evidence claims.'
                                      + (' Include at most eight distinct claims.' if structured_probe else '')),
                            seed_namespace="probe",
                        )
                        probe = replace(probe, max_tokens=settings.get("probe_max_tokens", 256), recall_json=structured_probe)
                        probe_view = self.context.render(memories[item], histories[item], probe, self.budget)
                        probe_keys.append((item, agent))
                        probe_requests.append(render_request(probe, probe_view))
                        probe_lengths.append(probe_view.extra["input_tokens"])
                        probe_audits.append(audit_view(probe_view, history_audit, source_ids) if audit_probe else None)
                props, states = trackers[item].observe(
                    step, histories[item][-1], shown, stored,
                )
                if step == anchor:
                    fixed_targets[item] = trackers[item].known.copy()
                if not previously_recorded:
                    record.update(propositions=props, transitions=states, probes=[])

            longest = max(probe_lengths, default=0)
            depth = length_band(longest)
            phase = "probe" if depth == "bounded" else f"probe_{depth}"
            if self.adaptation and probe_requests:
                replies = self.adaptation.generate(probe_keys, probe_requests, probe_states, phase)
            else:
                replies = self.backend.generate(probe_requests, reuse=False, phase=phase, input_tokens_max=longest)
            for (item, agent), request, gen, probe_audit in zip(probe_keys, probe_requests, replies, probe_audits):
                status, recalled = parse_probe(gen.text, gen.finish_reason)
                shown = request.prompt if request.context_overflow is None else ""
                target = fixed_targets.get(item)
                response = trackers[item].score_probe(step, agent, recalled, shown, target_ids=target)
                if target is not None:
                    response["probe_target_round"] = anchor
                    response["probe_context"] = probe_audit
                    if offline:
                        response["probe_source_job"] = self.job.get("source_job")
                if self.adaptation:
                    response["adapter_checkpoint"] = adapter_checkpoint(probe_states[item].get(str(agent)))
                if self.prompt_only:
                    response["history_omitted"] = True
                records[item]["probes"].append({**response, "probe_status": status, "generation": asdict(gen)})
            self.store.write("information", step, {item: record for item, record in records.items() if item not in saved})
        return True

    def branch(self, source):
        options = self.job["interventions"]
        if not options.get("actions"):
            return True
        times = {time for time in options["rounds"] if time <= self.rounds}
        if not times:
            return True
        histories = defaultdict(list)
        for step in range(max(times) + 1):
            if self.stopping():
                return False
            fixed = source.steps("debate", step)
            for item in self.samples:
                histories[item].append(turns_in(fixed[item]))
            if step not in times:
                continue
            saved = self.store.steps("branches", step)
            requests, keys = [], []
            details = defaultdict(list)
            for item, sample in self.samples.items():
                if item in saved:
                    continue
                memory = self.context.restore(fixed[item]["memory"])
                for action, agent, request, meta in fork_requests(
                    sample, histories[item], memory, self.job, self.context, self.backend, self.budget,
                ):
                    requests.append(request)
                    keys.append((item, action, agent))
                    details[item, action].append(meta)
            turns = defaultdict(list)
            longest = max(
                (meta.get("view", {}).get("input_tokens") or 0 for entries in details.values() for meta in entries),
                default=0,
            )
            depth = length_band(longest)
            generated = self.backend.generate(
                requests, phase=f"interventions_{depth}", input_tokens_max=longest,
            )
            for (item, action, agent), gen in zip(keys, generated):
                turns[item, action].append(parse_job_turn(self.job, agent, step + 1, gen))
            results = {item: {} for item in self.samples if item not in saved}
            for (item, action), group in turns.items():
                results[item][action] = intervention_metrics(
                    self.samples[item], fixed[item]["metrics"], group, details[item, action], self.job,
                )
            self.store.write("branches", step, results)
        return True

    def export(self):
        root = self.store.path
        labels = job_labels(self.job)
        def flat(kind, sections):
            for item, step, record in self.store.records(kind):
                for key in sections:
                    for row in record[key]:
                        yield {**row, **labels, "item_id": item, "round": step}

        if self.job["mode"] == "debate":
            write_jsonl(root / "metrics/rounds.jsonl", (
                {**labels, "item_id": item, "round": step, **record["metrics"]}
                for item, step, record in self.store.records("debate")
            ))
            write_jsonl(root / "raw/agent_responses.jsonl", flat("debate", ["turns"]))
            if self.disclosures:
                write_jsonl(root / "contexts/disclosure.jsonl", (
                    {**labels, "item_id": item, "round": step, **record["disclosure"]}
                    for item, step, record in self.store.records("debate")
                ))
            if self.adaptation:
                write_jsonl(root / "metrics/adapter_updates.jsonl", flat("debate", ["adapter_updates"]))
            write_jsonl(root / "contexts/active.jsonl", (
                {**labels, "item_id": item, "round": step, "active": record["contexts"],
                 "memory": record["memory"], "update_generation": record["summary"],
                 "summary_references": record.get("summary_references")}
                for item, step, record in self.store.records("debate")
            ))
        if self.job["mode"] == "offline":
            if self.adaptation:
                write_jsonl(root / "metrics/adapter_updates.jsonl", flat("information", ["adapter_updates"]))
            write_jsonl(root / "contexts/replay.jsonl", (
                {**labels, "item_id": item, "round": step, "prompt_round": step + 1, "active": record.get("contexts", []),
                 "summary_references": record.get("summary_references")}
                for item, step, record in self.store.records("information")
            ))
        if self.job["mode"] in ("debate", "offline"):
            first = {}
            kind = "debate" if self.job["mode"] == "debate" else "information"
            for item, step, record in self.store.records(kind):
                for active in record.get("contexts", []):
                    if active.get("compression_active"):
                        first.setdefault((item, active["agent"]), step if kind == "debate" else step + 1)
            write_jsonl(root / "contexts/first_activation.jsonl", (
                {**labels, "item_id": item, "agent": agent, "first_active_round": first.get((item, agent))}
                for item in self.samples for agent in self.agents
            ))
        if self.job["mode"] in ("debate", "interventions") and self.job["interventions"]["actions"]:
            write_jsonl(root / "metrics/interventions.jsonl", (
                {**labels, "item_id": item, "round": step, "action": action, **result["metrics"]}
                for item, step, record in self.store.records("branches") for action, result in record.items()
            ))
            write_jsonl(root / "interventions/forks.jsonl", (
                {**labels, "item_id": item, "round": step, "action": action, **result}
                for item, step, record in self.store.records("branches") for action, result in record.items()
            ))
        if self.job["mode"] == "offline" or self.job["dataset"] in self.job["information"].get("datasets", []):
            for target in ("transitions", "propositions", "probes"):
                write_jsonl(root / f"information/{target}.jsonl", flat("information", [target]))
