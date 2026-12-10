"""Randomized timing of one private HiddenBench note with a length-matched control."""

from dataclasses import dataclass

from .schema import stable_id


NEUTRAL_TEXT = "Catalog labels: linen, ceramic, willow, graphite, amber, atlas, velvet, folder. "


def matched_sham(backend, target):
    material = NEUTRAL_TEXT * (target // max(1, backend.count_text(NEUTRAL_TEXT)) + 2)
    candidate = backend.clip(material, target)
    measured = backend.count_text(candidate)
    if measured == target:
        return candidate, measured
    alternatives = [(candidate, measured)]
    for offset in (-2, -1, 1, 2):
        nearby = backend.clip(material, max(0, target + offset))
        alternatives.append((nearby, backend.count_text(nearby)))
    return min(alternatives, key=lambda pair: abs(pair[1] - target))


@dataclass(frozen=True)
class TimedDisclosure:
    source_id: str
    owner: int
    note: str
    sham: str
    note_tokens: int
    sham_tokens: int
    first_round: int
    release_round: int | None

    @classmethod
    def prepare(cls, sample, job, backend):
        settings = job["disclosure"]
        private = [source for source in sample.evidence if source.owner is not None]
        if not private:
            raise ValueError(f"Timed disclosure requires private evidence in item {sample.id}.")
        source = min(private, key=lambda candidate: stable_id("hiddenbench-timed-disclosure-v1", sample.id, job["seed"], candidate.id))
        text = f"[{source.id}] {source.text}"
        tokens = backend.count_text(text)
        sham, sham_tokens = matched_sham(backend, tokens)
        return cls(source.id, source.owner, text, sham, tokens, sham_tokens,
                   settings.get("first_round", 4), settings["release_round"])

    def exposure(self, step, agent=None):
        if step < self.first_round:
            return "none", "", 0
        if self.release_round is not None and step >= self.release_round and agent != self.owner:
            return "note", self.note, self.note_tokens
        return "sham", self.sham, self.sham_tokens

    def record(self, step, exposed_agents):
        exposure, _, tokens = self.exposure(step)
        assignments = {agent: self.exposure(step, agent) for agent in exposed_agents}
        return {
            "source_id": self.source_id, "original_owner": self.owner,
            "first_round": self.first_round, "release_round": self.release_round,
            "exposure": exposure, "target_tokens": self.note_tokens,
            "injection_tokens": tokens, "exposed_agents": exposed_agents,
            "note_recipient_agents": [agent for agent, row in assignments.items() if row[0] == "note"],
            "sham_recipient_agents": [agent for agent, row in assignments.items() if row[0] == "sham"],
            "injection_tokens_by_agent": {str(agent): row[2] for agent, row in assignments.items()},
        }
