"""Select observed facts and independently provable claims for test-time memory."""

from collections import defaultdict
from dataclasses import dataclass, replace
import re

from .evaluation import LEADING_SOURCE_ID, SOURCE_CITATION, citation_labels
from .information import atomize, canonical, claim_fragments, terms
from .proof_memory import derive_proofs, literal
from .schema import stable_id


QUOTED_PAIR = re.compile(r'^\[\s*"([\w.:-]+)"\s*,\s*"(.*)"\s*\]$', re.DOTALL)


@dataclass(frozen=True)
class MemoryClaim:
    id: str
    text: str
    kind: str
    source_ids: tuple[str, ...]
    parent_ids: tuple[str, ...] = ()
    rule_id: str | None = None
    turn_id: str | None = None
    disclosure_turn_id: str | None = None
    absence_assumptions: tuple[tuple[str, str, str], ...] = ()

    def target(self):
        text = f"[{self.id}] {self.text}"
        if self.rule_id:
            provenance = ", ".join(f"[{key}]" for key in (*self.parent_ids, self.rule_id))
            text += f" Supported by {provenance}."
        if self.absence_assumptions:
            assumptions = ", ".join(" ".join(atom) for atom in self.absence_assumptions)
            text += f" Absent under the closed-world assumption: {assumptions}."
        return text


def source_claims(source):
    full = " ".join(source.text.split())
    texts = [full, *atomize(full)] if source.owner is not None else [full]
    seen = set()
    for text in texts:
        form = canonical(text)
        if not form or form in seen:
            continue
        seen.add(form)
        key = source.id if text == full else f"{source.id}:fragment:{stable_id(form)[:12]}"
        yield MemoryClaim(key, text, "source", (source.id,))


def turn_claims(turn):
    texts = (turn.reasoning, *turn.evidence, *turn.counterarguments, turn.revision_reason)
    quoted = (QUOTED_PAIR.sub(r"[\1] \2", text.strip()) for text in texts if text)
    return dict.fromkeys(part for text in quoted for part in (text, *claim_fragments(text)))


def unlabel(text, labels):
    leading = LEADING_SOURCE_ID.match(text)
    if leading and leading[1].casefold() in labels:
        text = text[leading.end():]
    return SOURCE_CITATION.sub(
        lambda match: " " if (match[1] or match[2]).casefold() in labels else match[0], text,
    ).strip()


def selective_claims(sample, agent, history, interval, max_claims, learned=()):
    """Read an already-observed prefix, authenticating owner disclosures as they occur."""
    if interval <= 0 or max_claims <= 0:
        return []

    available = {source.id for source in sample.evidence if source.owner in (None, agent)}
    sources = {source.id: source for source in sample.evidence}
    labels = {source_id.casefold(): source_id for source_id in sources}
    forms = defaultdict(list)
    known_forms = {}
    for source in sample.evidence:
        for claim in source_claims(source):
            form = canonical(claim.text)
            forms[form].append(claim)
            known_forms[claim.id] = form

    learned = set(learned)
    candidate_ids = set(learned)
    candidate_forms = {known_forms[key] for key in learned if key in known_forms}
    recent_from = len(history) - interval
    public, candidates = {}, []
    for index, turns in enumerate(history):
        observations = []
        for turn in turns:
            for text in turn_claims(turn):
                clean = unlabel(text, labels)
                if clean.endswith("?"):
                    continue
                form = canonical(clean)
                cited = {labels[label] for label in citation_labels(text) & labels.keys()}
                matches = [claim for claim in forms.get(form, ()) if not cited or cited.intersection(claim.source_ids)]
                turn_id = f"{turn.round}:{turn.agent}"
                observations.append((turn_id, text, clean, matches))
                # Only the original owner's matching words can open access to a private source.
                for claim in matches:
                    source_id = claim.source_ids[0]
                    if sources[source_id].owner == turn.agent and source_id not in available:
                        public.setdefault(claim.id, turn_id)

        if index < recent_from:
            continue

        proofs = {}
        if sample.dataset == "proofwriter":
            premises = tuple((key, source.text) for key, source in sources.items() if key in available or key in public)
            complete = len(premises) == len(sources)
            closed_world = complete and sample.question.casefold().startswith("use closed-world reasoning.")
            proofs = derive_proofs(premises, closed_world)
        for turn_id, text, clean, matches in observations:
            pointer = labels.get(text.strip().strip("[]()").casefold())
            if pointer in available and pointer in known_forms:
                matches = forms[known_forms[pointer]]
                matches = [claim for claim in matches if claim.id == pointer]
            exposed = [claim for claim in matches if claim.source_ids[0] in available or claim.id in public]
            selected = [replace(claim, turn_id=turn_id, disclosure_turn_id=public.get(claim.id)) for claim in exposed]
            if not selected and proofs:
                atom = literal(clean)
                proof = proofs.get(atom)
                if proof and proof.rule_id and (*atom[:3], not atom[3]) not in proofs:
                    selected = [MemoryClaim(proof.id, clean, "derived", proof.source_ids,
                                            proof.parents, proof.rule_id, turn_id,
                                            absence_assumptions=proof.absence_assumptions)]
            for claim in selected:
                key = canonical(claim.text)
                if claim.id in candidate_ids or key in candidate_forms:
                    continue
                if claim.kind == "source" and claim.source_ids[0] in learned:
                    continue
                candidates.append(claim)
                candidate_ids.add(claim.id)
                candidate_forms.add(key)

    question = terms(sample.question)
    fragments = {claim.source_ids[0] for claim in candidates if claim.kind == "source" and claim.id != claim.source_ids[0]}
    fragments.update(key.split(":fragment:", 1)[0] for key in learned if ":fragment:" in key)
    ranked = sorted((claim for claim in candidates if claim.id not in fragments),
                    key=lambda claim: (-len(terms(claim.text) & question), canonical(claim.text)))
    return ranked[:max_claims]
