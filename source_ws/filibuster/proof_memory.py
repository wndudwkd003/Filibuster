"""Forward-chain on the controlled English of visible ProofWriter sources."""

from dataclasses import dataclass
from functools import lru_cache
import re

from .information import canonical
from .schema import stable_id


VERBS = ("chase", "eat", "like", "need", "see", "visit")
VERB_STEMS = {form: stem for stem in VERBS for form in (stem, stem + "s")}
PREDICATES = "|".join((*VERB_STEMS, "does not", "do not", "is", "are"))
LITERAL = re.compile(rf"^([a-z][a-z ]*?) ({PREDICATES}) ([a-z][a-z ]*)$")
ENTITY = re.compile(r"(?:the )?[a-z][a-z ]*")
QUANTIFIED = re.compile(r"^(?:all )?([a-z ,]+?) (?:things|people) are ((?:not )?[a-z]+)$")
PROPERTY = re.compile(r"(?:not )?[a-z]+")
VARIABLE_WORDS = frozenset(("it", "they", "something", "someone"))
VARIABLE = "?x"


@dataclass(frozen=True)
class Proof:
    id: str
    source_ids: tuple[str, ...]
    parents: tuple[str, ...] = ()
    rule_id: str | None = None
    absence_assumptions: tuple[tuple[str, str, str], ...] = ()


def entity(text, variables):
    if text in VARIABLE_WORDS:
        return VARIABLE if variables else None
    return text.removeprefix("the ") if ENTITY.fullmatch(text) else None


def literal(text, variables=False):
    matched = LITERAL.fullmatch(canonical(text))
    if not matched:
        return None
    subject, verb, value = matched.groups()
    subject = entity(subject, variables)
    if not subject:
        return None
    if verb in ("is", "are"):
        return (subject, "is", value.removeprefix("not "), value.startswith("not ")) if PROPERTY.fullmatch(value) else None
    negative = verb in ("does not", "do not")
    if negative:
        verb, _, value = value.partition(" ")
    verb, value = VERB_STEMS.get(verb), entity(value, variables)
    return (subject, verb, value, negative) if verb and value else None


def conjunction(text):
    atoms = []
    for phrase in text.split(" and "):
        atom = literal(phrase, variables=True)
        if atom is None and atoms and atoms[-1][1] == "is" and PROPERTY.fullmatch(phrase):
            atom = (atoms[-1][0], "is", phrase.removeprefix("not "), phrase.startswith("not "))
        if atom is None:
            return ()
        atoms.append(atom)
    return tuple(atoms)


def rule(text):
    normalized = canonical(text)
    if normalized.startswith("if ") and " then " in normalized:
        condition, target = normalized[3:].split(" then ", 1)
        premise = conjunction(condition)
        consequence = literal(target, variables=True)
        if premise and consequence and (VARIABLE not in consequence or any(VARIABLE in atom for atom in premise)):
            return premise, consequence
    matched = QUANTIFIED.fullmatch(normalized)
    if matched:
        attributes, target = matched.groups()
        values = [value for value in attributes.split() if value != "and"]
        return tuple((VARIABLE, "is", value, False) for value in values), (
            VARIABLE, "is", target.removeprefix("not "), target.startswith("not "),
        )
    return None


@lru_cache(maxsize=512)
def derive_proofs(sources, closed_world=False):
    """Use source text only and return deterministic source and parent provenance."""
    facts, rules, entities = {}, [], set()
    for source_id, text in sources:
        parsed = rule(text)
        if parsed:
            rules.append((source_id, *parsed))
            atoms = (*parsed[0], parsed[1])
        elif atom := literal(text):
            facts.setdefault(atom, Proof(source_id, (source_id,)))
            atoms = (atom,)
        else:
            continue
        for subject, relation, value, _ in atoms:
            entities.add(subject)
            if relation != "is":
                entities.add(value)
    entities.discard(VARIABLE)
    grounded = []
    for rule_id, parents, consequence in rules:
        for value in sorted(entities) if any(VARIABLE in atom for atom in (*parents, consequence)) else (None,):
            atoms = tuple(tuple(value if field == VARIABLE else field for field in atom) for atom in (*parents, consequence))
            grounded.append((rule_id, atoms[:-1], atoms[-1]))

    if closed_world:
        # Overestimate what the complete theory could prove by ignoring all negative guards.
        # This certifies absence only when even this permissive closure cannot produce a fact.
        possible = set(facts)
        changed = True
        while changed:
            changed = False
            for _, parents, consequence in grounded:
                if consequence not in possible and all(parent[3] or parent in possible for parent in parents):
                    possible.add(consequence)
                    changed = True
        for _, parents, _ in grounded:
            for parent in parents:
                positive = (*parent[:3], False)
                if parent[3] and positive not in possible:
                    facts.setdefault(parent, Proof(
                        "absence:" + stable_id(parent)[:16], (), absence_assumptions=(parent[:3],),
                    ))

    changed = True
    while changed:
        changed = False
        for rule_id, parents, consequence in grounded:
            if consequence in facts or any(parent not in facts for parent in parents):
                continue
            nodes = [facts[parent] for parent in parents]
            sources = {rule_id} | {source for node in nodes for source in node.source_ids}
            assumptions = {atom for node in nodes for atom in node.absence_assumptions}
            facts[consequence] = Proof(
                "proof:" + stable_id(consequence)[:16], tuple(sorted(sources)), tuple(node.id for node in nodes), rule_id,
                tuple(sorted(assumptions)),
            )
            changed = True
    return facts
