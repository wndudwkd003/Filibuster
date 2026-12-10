"""Offline information tracking against observed turns and the exact rendered contexts."""

from collections import defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache
from hashlib import blake2s
import re
from statistics import mean
from typing import Protocol
import unicodedata

from .evaluation import citation_labels, strip_citation_labels
from .schema import Sample, Turn, answer_text, json_object, unicode_text


PROBE_INSTRUCTION = (
    'Without solving the task or guessing, list the distinct concrete facts and intermediate '
    'inferences you can recall from your available material. Write each in a standalone '
    'sentence and preserve important qualifiers. Respond only with JSON in the form '
    '{"recalled":["a fact or inference"]}.'
)

PROBE_SCORE_FIELDS = ("recalled_count", "recall_rate", "recall_rate_present", "recall_rate_absent", "recalled_ids")


def parse_probe(text: str, finish_reason: str) -> tuple[str, list[str] | None]:
    if finish_reason == "length":
        return "length", None
    if finish_reason in ("context_overflow", "generation_error", "error", "abort"):
        return "execution_failed", None
    recalled = json_object(answer_text(text)).get("recalled")
    if not isinstance(recalled, list) or any(not isinstance(item, str) or not item.strip() for item in recalled):
        return "malformed", None
    return "valid", [unicode_text(item.strip()) for item in recalled]

TOKEN = re.compile(r"\d+(?:\.\d+)+|[^\W_]+(?:[-'][^\W_]+)*|[-=<>±−+%]", re.UNICODE)
BOUNDARY = re.compile(r"(?<=[.!?])\s+|[\n;]+")
TRAILING_CITATION_SPACE = re.compile(
    r"(?<=[.!?])[ \t]+(?=(?:\[[\w.:-]+\]|\([\w.:-]+\))(?=\s*(?:$|[.!?;\n])))",
)
LEADING_LABEL = re.compile(r"^\s*(?:(?:[-*•]|\d+[.)])\s+|(?:evidence|reasoning|answer):\s*)", re.I)
INFERENCE_LABEL = re.compile(r"^(?:(?:therefore|hence|thus|consequently|so)[:,]?\s+|(?:it follows|we know|i conclude) that\s+)", re.I)
STOP_WORDS = frozenset("a an and are as at be by for from had have in is it of on or that the to was were with".split())


@lru_cache(maxsize=32768)
def _cached_canonical(text: str) -> str:
    return _canonical(text)


def _canonical(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    return " ".join(TOKEN.findall(text))


def canonical(text: str) -> str:
    # Full prompts can contain tens of thousands of tokens and rarely repeat.
    return _cached_canonical(text) if len(text) <= 2048 else _canonical(text)


@lru_cache(maxsize=32768)
def terms(text: str) -> frozenset[str]:
    return frozenset(canonical(text).split()) - STOP_WORDS


def atomize(text: str) -> list[str]:
    return [
        content for fragment in BOUNDARY.split(text)
        if len(canonical(content := LEADING_LABEL.sub("", fragment).strip()).split()) >= 2
    ]


def claim_fragments(text: str) -> list[str]:
    claims = []
    for original in atomize(TRAILING_CITATION_SPACE.sub("", text)):
        content = INFERENCE_LABEL.sub("", original)
        claims.extend(part.strip() for part in re.split(r"\s+because\s+", content, maxsplit=1, flags=re.I))
    return claims


def contains(text: str, value: str) -> bool:
    return bool(value) and f" {value} " in text


def ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def visible_text(text: str, source_labels=()) -> str:
    return f" {canonical(strip_citation_labels(text, source_labels))} "


class EntailmentJudge(Protocol):
    threshold: float

    def predict(self, pairs: list[tuple[str, str]]) -> list[tuple[float, float]]: ...


class NLIJudge:
    """Lazy optional textual entailment and contradiction scorer."""

    def __init__(
        self,
        model_id: str = "cross-encoder/nli-deberta-v3-base",
        revision: str = "6c749ce3425cd33b46d187e45b92bbf96ee12ec7",
        batch_size: int = 64,
        threshold: float = 0.90,
        device: str = "cuda",
    ):
        self.model_id = model_id
        self.revision = revision
        self.batch_size = batch_size
        self.threshold = threshold
        self.device = device
        self.cache: dict[tuple[str, str], tuple[float, float]] = {}

    def _load(self) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, revision=self.revision)
        dtype = torch.bfloat16 if self.device.startswith("cuda") else torch.float32
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_id, revision=self.revision, dtype=dtype, use_safetensors=True,
        ).to(self.device).eval()
        labels = {label.lower(): int(index) for index, label in self.model.config.id2label.items()}
        self.entailment = labels["entailment"]
        self.contradiction = labels["contradiction"]

    def predict(self, pairs: list[tuple[str, str]]) -> list[tuple[float, float]]:
        if not pairs:
            return []
        if len(self.cache) > 50000:
            self.cache.clear()
        missing = list(dict.fromkeys(pair for pair in pairs if pair not in self.cache))
        if missing and not hasattr(self, "model"):
            self._load()
        for start in range(0, len(missing), self.batch_size):
            block = missing[start:start + self.batch_size]
            premise, hypothesis = zip(*block)
            inputs = self.tokenizer(
                list(premise), list(hypothesis), truncation=True, max_length=512,
                padding=True, pad_to_multiple_of=8, return_tensors="pt",
            ).to(self.device)
            with self.torch.inference_mode():
                logits = self.model(**inputs).logits.float().softmax(dim=-1)
            values = logits[:, [self.entailment, self.contradiction]].tolist()
            self.cache.update({pair: tuple(value) for pair, value in zip(block, values)})
        return [self.cache[pair] for pair in pairs]


@dataclass(frozen=True)
class Atom:
    id: str
    text: str
    source_ids: tuple[str, ...] = ()
    parent_ids: tuple[str, ...] = ()
    verification: str = "uncertain"
    method: str = "unverified"
    information_type: str = "unsupported_claim"
    relevance: bool | None = None


def relevance(source_ids: tuple[str, ...], sources: dict) -> bool | None:
    labels = [sources[source_id].relevant for source_id in source_ids if source_id in sources]
    if any(label is True for label in labels):
        return True
    if labels and all(label is False for label in labels):
        return False
    return None


class InformationTracker:
    def __init__(self, sample: Sample, judge: EntailmentJudge | None = None):
        self.sample = sample
        self.judge = judge
        self.sources = {source.id: source for source in sample.evidence}
        self.source_labels = {source_id.casefold(): source_id for source_id in self.sources}
        self.source_claims = defaultdict(list)
        for source in sample.evidence:
            for text in sorted(set(atomize(source.text) + [source.text.strip()])):
                if text:
                    self.source_claims[canonical(text)].append((source, text))

        self.verified = {}
        proof = sample.metadata.get("propositions", [])
        for row in proof:
            sources = tuple(row.get("source_ids", []))
            proposition_id = f"proof:{row['id']}"
            parents = tuple(f"proof:{value}" for value in row.get("parent_ids", []))
            atom = Atom(
                proposition_id, row["text"], sources, parents, row["status"], "symbolic_proof",
                "derived_proposition", relevance(sources, self.sources),
            )
            for alias in [row["text"], *row.get("aliases", [])]:
                self.verified[canonical(alias)] = atom

        self.by_key: dict[str, Atom] = {}
        self.catalogue: dict[str, Atom] = {}
        self.forms: dict[str, set[str]] = defaultdict(set)
        self.fact_surfaces: dict[str, set[str]] = defaultdict(set)
        self.seen_round: dict[str, int] = {}
        self.seen_agents: dict[str, set[int]] = defaultdict(set)
        self.previous: dict[int | None, set[str]] = {}
        self.previously_present: dict[int | None, set[str]] = defaultdict(set)
        self.archive: set[str] = set()
        self.shared: set[str] = set()
        self.known: set[str] = set()
        self.last_round = -1
        self.last_present: dict[int, set[str]] = {}
        self.last_stored: dict[int, set[str]] = {}

    def _source_atom(self, text: str, source_ids: tuple[str, ...], method: str) -> Atom:
        identifier = blake2s(canonical(text).encode(), digest_size=8).hexdigest()
        return Atom(
            f"source:{identifier}", text, source_ids, (), "valid", method, "source_evidence",
            relevance(source_ids, self.sources),
        )

    def _exact_atom(self, key: str, cited: set[str]) -> Atom | None:
        matches = self.source_claims.get(key)
        if matches:
            candidates = {source.id for source, _ in matches}
            cited_candidates = candidates & cited
            identified = cited_candidates if cited_candidates else candidates if len(candidates) == 1 else set()
            source_ids = tuple(sorted(identified))
            _, text = min(matches, key=lambda item: (item[0].id, item[1]))
            return self._source_atom(text, source_ids, "exact_source_content")
        return self.verified.get(key)

    def _semantics(self, unresolved: dict[str, str]) -> dict[str, Atom]:
        if not unresolved or self.judge is None:
            return {}
        reference = [
            (text, self._source_atom(text, (source.id,), "nli_source_entailment"))
            for options in self.source_claims.values()
            for source, text in options if len(text) <= 1400
        ]
        symbolic = {
            atom.id: atom for atom in self.verified.values()
            if atom.verification == "valid" and atom.id not in self.catalogue
        }
        reference.extend(
            (atom.text, replace(atom, method="nli_symbolic_alias"))
            for atom in symbolic.values()
        )
        reference.extend(
            (atom.text, atom) for atom in self.catalogue.values()
            if atom.verification != "invalid"
        )
        requests = []
        for key, text in unresolved.items():
            for premise, atom in nearest(text, reference):
                requests.append((key, premise, text, atom))
        pairs = [(premise, claim) for _, premise, claim, _ in requests]
        pairs += [(claim, premise) for _, premise, claim, _ in requests]
        predictions = self.judge.predict(pairs)
        forward, backward = predictions[:len(requests)], predictions[len(requests):]
        best: dict[str, tuple[float, Atom]] = {}
        for (key, _, _, atom), (forward_score, _), (backward_score, _) in zip(requests, forward, backward):
            entails = min(forward_score, backward_score)
            if entails >= self.judge.threshold and (key not in best or entails > best[key][0]):
                best[key] = (entails, atom)
        return {key: atom for key, (_, atom) in best.items()}

    def _resolve(self, text: str, semantics: dict[str, Atom]) -> tuple[Atom, str, list[str]]:
        cited = sorted(self.source_labels[label] for label in citation_labels(text) & self.source_labels.keys())
        text = strip_citation_labels(text, self.source_labels)
        key = canonical(text)
        atom = self._exact_atom(key, set(cited)) or self.by_key.get(key) or semantics.get(key)
        if atom is None:
            identifier = blake2s(key.encode(), digest_size=8).hexdigest()
            atom = Atom(f"claim:{identifier}", text)
        return atom, key, cited

    def _present_in(self, shown: str, eligible: set[str]) -> set[str]:
        shown = shown.replace(self.sample.question, "", 1)
        normalized = visible_text(shown, self.source_labels)
        present = {
            identifier for identifier in eligible
            if any(contains(normalized, form) for form in self.forms[identifier])
        }
        if self.judge is None or not shown:
            return present
        fragments = [(text, None) for text in atomize(shown) if len(text) <= 1200]
        pairs = []
        candidates = []
        for identifier in sorted(eligible - present):
            claim = self.catalogue[identifier].text
            for premise, _ in nearest(claim, fragments, limit=2):
                pairs.append((premise, claim))
                candidates.append(identifier)
        for identifier, (entails, _) in zip(candidates, self.judge.predict(pairs)):
            if entails >= self.judge.threshold:
                present.add(identifier)
        return present

    def _metrics(self, agent: int | None, now: set[str], stored: set[str] | None) -> dict:
        previous = self.previous.get(agent, set())
        lost = previous - now
        previously_lost = self.previously_present[agent] - previous
        recovered = now & previously_lost
        scored = {item for item in self.known if self.catalogue[item].relevance is not None}
        relevant = {item for item in scored if self.catalogue[item].relevance}
        self.previous[agent] = now
        self.previously_present[agent].update(now)
        return {
            "scope": "group" if agent is None else "agent",
            "agent": agent,
            "known_valid": len(self.known),
            "archived_valid": len(self.archive),
            "stored_valid": len(stored) if stored is not None else None,
            "present_valid": len(now),
            "retention": ratio(len(now), len(self.known)),
            "relevance_label_coverage": ratio(len(scored), len(self.known)),
            "relevant_known": len(relevant),
            "relevant_present": len(now & relevant),
            "relevant_retention": ratio(len(now & relevant), len(relevant)),
            "loss": len(lost),
            "loss_rate": ratio(len(lost), len(previous)),
            "newly_accessible": len((now - previous) - recovered),
            "recovered": len(recovered),
            "recovery_rate": ratio(len(recovered), len(previously_lost)),
            "present_ids": sorted(now),
            "lost_ids": sorted(lost),
            "recovered_ids": sorted(recovered),
        }

    def _shared_sources(self, agent: int, shown: str) -> set[str]:
        shown = shown.replace(self.sample.question, "", 1)
        normalized = visible_text(shown, self.source_labels)
        attributed = None
        shared = set()
        for source_id, forms in self.fact_surfaces.items():
            owner = self.sources[source_id].owner
            if owner is None or owner == agent:
                continue
            for form in forms:
                if not contains(normalized, form):
                    continue
                candidates = {source.id for source, _ in self.source_claims.get(form, [])}
                if len(candidates) > 1:
                    if attributed is None:
                        attributed = defaultdict(list)
                        for fragment in claim_fragments(shown):
                            for label in citation_labels(fragment) & self.source_labels.keys():
                                attributed[self.source_labels[label]].append(visible_text(fragment, self.source_labels))
                    if not any(contains(fragment, form) for fragment in attributed[source_id]):
                        continue
                shared.add(source_id)
                break
        return shared

    def observe(
        self,
        round_index: int,
        turns: list[Turn],
        shown: dict[int, str],
        stored: dict[int, str] | None = None,
    ) -> tuple[list[dict], list[dict]]:
        """Track generated round t and post-round t text as rendered for each agent."""
        before = self.known.copy()
        previous_catalogue = set(self.catalogue)
        claims = [
            (turn.agent, origin, text)
            for turn in turns
            for origin, values in (("reasoning", [turn.reasoning]), ("evidence", turn.evidence))
            for value in values
            for text in claim_fragments(value)
            if text.strip().casefold() not in self.source_labels and strip_citation_labels(text, self.source_labels)
        ]
        unresolved = {}
        for _, _, text in claims:
            clean = strip_citation_labels(text, self.source_labels)
            key = canonical(clean)
            if key not in self.by_key and self._exact_atom(key, set()) is None:
                unresolved[key] = clean
        semantics = self._semantics(unresolved)
        records = []
        observed = set()
        for agent, origin, text in claims:
            atom, key, cited = self._resolve(text, semantics)
            prior_round = self.seen_round.setdefault(atom.id, round_index)
            prior_agents = sorted(self.seen_agents[atom.id]) if prior_round < round_index else []
            if prior_round == round_index:
                novelty = "novel"
            elif atom.id in self.previously_present[None] - self.previous.get(None, set()):
                novelty = "recovered"
            else:
                novelty = "redundant"
            same_round_duplicate = prior_round == round_index and atom.id in observed
            observed.add(atom.id)
            self.forms[atom.id].add(key)
            self.forms[atom.id].add(canonical(atom.text))
            prior = self.catalogue.get(atom.id)
            if prior and atom.information_type == "source_evidence":
                origins = tuple(sorted(set(atom.source_ids) | set(prior.source_ids)))
                self.catalogue[atom.id] = replace(atom, source_ids=origins, relevance=relevance(origins, self.sources))
            else:
                self.catalogue[atom.id] = atom
            self.by_key[key] = atom
            if atom.verification == "valid":
                self.known.add(atom.id)
                self.archive.add(atom.id)
                for source_id in atom.source_ids:
                    if atom.information_type == "source_evidence" and source_id in self.sources:
                        self.fact_surfaces[source_id].add(key)
            records.append({
                "round": round_index, "agent": agent, "agent_id": agent, "proposition_id": atom.id,
                "occurrence_text": text, "canonical_text": atom.text, "origin": origin,
                "first_seen_round": prior_round, "source_ids": list(atom.source_ids),
                "claimed_source_ids": cited, "parent_proposition_ids": list(atom.parent_ids),
                "candidate_exact_source_ids": sorted({source.id for source, _ in self.source_claims.get(key, [])}),
                "prior_speakers": prior_agents,
                "information_type": atom.information_type, "novelty_status": novelty,
                "same_round_duplicate": same_round_duplicate,
                "verification_status": atom.verification, "verification_method": atom.method,
                "task_relevance": atom.relevance,
            })
        for row in records:
            self.seen_agents[row["proposition_id"]].add(row["agent"])

        present = {agent: self._present_in(text, self.known) for agent, text in shown.items()}
        stored_sets = {
            agent: self._present_in(text, self.known) for agent, text in (stored or {}).items()
        }
        for agent, text in shown.items():
            self.shared.update(self._shared_sources(agent, text))
        self.last_round = round_index
        self.last_present = present
        self.last_stored = stored_sets
        groups = [self._metrics(agent, now, stored_sets.get(agent)) for agent, now in present.items()]
        union = set().union(*present.values())
        stored_union = set().union(*stored_sets.values()) if stored_sets else None
        group = self._metrics(None, union, stored_union)
        gain = self.known - before
        new_by_agent = defaultdict(set)
        for occurrence in records:
            if occurrence["proposition_id"] in gain:
                new_by_agent[occurrence["agent"]].add(occurrence["proposition_id"])
        for row in groups:
            new = new_by_agent[row["agent"]]
            row.update(
                gain=len(new),
                source_gain=sum(self.catalogue[atom_id].information_type == "source_evidence" for atom_id in new),
                derived_gain=sum(self.catalogue[atom_id].information_type == "derived_proposition" for atom_id in new),
            )
        private_total = sum(source.owner is not None for source in self.sources.values())
        group.update({
            "agent_mean_retention": mean(row["retention"] for row in groups) if groups and self.known else None,
            "gain": len(gain),
            "source_gain": sum(self.catalogue[atom_id].information_type == "source_evidence" for atom_id in gain),
            "derived_gain": sum(self.catalogue[atom_id].information_type == "derived_proposition" for atom_id in gain),
            "verified_relevant_gain": sum(self.catalogue[atom_id].relevance is True for atom_id in gain),
            "semantic_redundancy_rate" if self.judge else "lexical_redundancy_rate":
                ratio(len(observed & previous_catalogue), len(observed)),
            "same_round_duplicate_rate": ratio(sum(row["same_round_duplicate"] for row in records), len(records)),
            "unsupported_claim_rate": ratio(sum(row["verification_status"] == "uncertain" for row in records), len(records)),
            "invalid_claim_rate": ratio(sum(row["verification_status"] == "invalid" for row in records), len(records)),
            "private_shared": len(self.shared), "private_total": private_total,
            "private_sharing_rate": ratio(len(self.shared), private_total),
        })
        groups.append(group)
        for row in groups:
            row.update(round=round_index, information_method="nli_assisted" if self.judge else "exact_symbolic")
        return records, groups

    def score_probe(self, round_index: int, agent: int, recalled: list[str] | None, shown: str | None = None,
                    *, target_ids: set[str] | None = None) -> dict:
        claims = [
            claim for text in (recalled or ()) for claim in claim_fragments(text)
            if claim.strip().casefold() not in self.source_labels
        ]
        semantic_candidates = {
            canonical(clean): clean for claim in claims
            if (clean := strip_citation_labels(claim, self.source_labels))
            and canonical(clean) not in self.by_key
            and self._exact_atom(canonical(clean), set()) is None
        }
        semantics = self._semantics(semantic_candidates)
        known = self.known if target_ids is None else self.known & target_ids
        question = visible_text(self.sample.question, self.source_labels)
        prompted = {
            identifier for identifier in known
            if any(contains(question, form) for form in self.forms[identifier])
        }
        eligible = known - prompted
        recovered = {self._resolve(claim, semantics)[0].id for claim in claims} & eligible
        present = (
            self._present_in(shown, eligible) if shown is not None
            else self.last_present.get(agent, set()) & eligible
        )
        stored = self.last_stored.get(agent)
        metrics = {
            "round": round_index, "agent": agent, "target_count": len(eligible),
            "query_mentions_excluded": len(prompted),
            "stored_count": len(stored & eligible) if stored is not None else None,
            "present_count": len(present),
            "recalled_count": len(recovered),
            "recall_rate": ratio(len(recovered), len(eligible)),
            "recall_rate_present": ratio(len(recovered & present), len(present)),
            "recall_rate_absent": ratio(len(recovered - present), len(eligible - present)),
            "recalled_ids": sorted(recovered),
        }
        if recalled is None:
            metrics.update(dict.fromkeys(PROBE_SCORE_FIELDS))
        if target_ids is not None:
            metrics.update(eligible_ids=sorted(eligible), absent_eligible_ids=sorted(eligible - present))
        return metrics


def nearest(text: str, reference: list[tuple[str, object]], limit: int = 4) -> list[tuple[str, object]]:
    tokens = terms(text)
    scored = []
    for order, (premise, value) in enumerate(reference):
        other = terms(premise)
        shared = len(tokens & other)
        if shared:
            scored.append((shared / len(tokens | other), order, premise, value))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [(premise, value) for _, _, premise, value in scored[:limit]]
