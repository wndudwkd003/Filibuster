"""Read ProofWriter's machine-generated Datalog proof traces and their provenance."""

import re
from collections import defaultdict

from .schema import Evidence, Sample, stable_id


SOURCE_ID = re.compile(r"\b(?:triple|rule)\d+\b")
PROOF_TOKENS = re.compile(r"\(|\)|->|%|[\w]+")
ATOM = re.compile(r'\("([^"]+)" "([^"]+)" "([^"]+)" "([+~-])"\)')


def _proof_nodes(representation: str) -> list:
    frames = [[]]
    for word in PROOF_TOKENS.findall(representation):
        if word == "(":
            branch = []
            frames[-1].append(branch)
            frames.append(branch)
        elif word == ")" and len(frames) > 1:
            frames.pop()
        else:
            frames[-1].append(word)
    return frames[0]


def _walk_proof(expression: list, traces: dict) -> list[str]:
    if len(expression) == 3 and expression[1] == "->":
        premises, _, conclusion = expression
        if isinstance(premises, list) and isinstance(conclusion, list) and len(conclusion) == 3:
            rule, _, node = conclusion
            if isinstance(rule, str) and SOURCE_ID.fullmatch(rule) and isinstance(node, str):
                parents = _walk_proof(premises, traces)
                traces[node] = (rule, parents)
                return [node]
    leaves = []
    for item in expression:
        if isinstance(item, list):
            leaves.extend(_walk_proof(item, traces))
        elif SOURCE_ID.fullmatch(item):
            leaves.append(item)
    return leaves


def _intermediate_id(text: str) -> str:
    return "derived-" + stable_id("proofwriter", text.rstrip(".").casefold())[:16]


def _intermediates(proofs: list[dict], valid_sources: set[str]) -> dict:
    propositions = {}
    for proof in proofs:
        raw_intermediates = proof.get("intermediates") or {}
        if not isinstance(raw_intermediates, dict):
            continue
        traces = {}
        _walk_proof(_proof_nodes(proof["representation"]), traces)
        sources_by_node = {}
        for node, (rule, parents) in traces.items():
            if node not in raw_intermediates or rule not in valid_sources:
                continue
            text = raw_intermediates[node]["text"]
            source_ids = {rule}
            for parent in parents:
                source_ids.update(sources_by_node.get(parent, {parent}) & valid_sources)
            sources_by_node[node] = source_ids
            proposition_id = _intermediate_id(text)
            record = {
                "id": proposition_id,
                "text": text,
                "source_ids": sorted(source_ids),
                "parent_ids": sorted({
                    _intermediate_id(raw_intermediates[parent]["text"])
                    for parent in parents if parent in raw_intermediates
                }),
                "status": "valid",
            }
            propositions.setdefault(proposition_id, record)
    return propositions


def _opposite(text: str, representation: str) -> str:
    atom = ATOM.fullmatch(representation)
    if not atom:
        return ""
    _, relation, _, sign = atom.groups()
    if sign in ("-", "~"):
        return re.sub(r"\bis not\b", "is", text, count=1, flags=re.I) if relation == "is" else re.sub(
            r"\bdoes not\s+\w+", relation, text, count=1, flags=re.I,
        )
    if relation == "is":
        return re.sub(r"\bis\b", "is not", text, count=1, flags=re.I)
    return re.sub(rf"\b{re.escape(relation)}\b", lambda _: f"does not {_verb_base(relation)}", text, count=1, flags=re.I)


def _verb_base(verb: str) -> str:
    overrides = {"chases": "chase", "sees": "see", "likes": "like", "needs": "need", "visits": "visit", "eats": "eat"}
    return overrides.get(verb, verb.removesuffix("s"))


def proof_answer(value) -> str:
    return str(value).strip().lower()


def make_proof_sample(
    sample_id: str, world: str, row: dict, item: dict, group: str,
) -> Sample:
    answer = proof_answer(item["answer"])
    source_records = row["triples"] | row["rules"]
    source_ids = set(source_records)
    query_proofs = item.get("proofsWithIntermediates") or []
    supporting = {
        source for proof in query_proofs for source in SOURCE_ID.findall(proof["representation"])
    }
    evidence = [
        Evidence(source_id, value["text"], relevant=source_id in supporting if supporting else None)
        for source_id, value in source_records.items()
    ]
    proof_details = row.get("proofDetails") or []
    proofs = [proof for detail in proof_details for proof in (detail.get("proofsWithIntermediates") or [])]
    derivations = _intermediates(proofs + query_proofs, source_ids)
    original_atoms = defaultdict(list)
    for source_id, fact in row["triples"].items():
        original_atoms[fact["text"].rstrip(".").casefold()].append(source_id)
    for detail in proof_details:
        claim = detail["text"]
        key = claim.rstrip(".").casefold()
        proposition_id = _intermediate_id(claim)
        if proposition_id not in derivations and key not in original_atoms:
            proof_choices = detail.get("proofsWithIntermediates") or []
            if proof_choices:
                derivations[proposition_id] = {
                    "id": proposition_id, "text": claim,
                    "source_ids": sorted(set(SOURCE_ID.findall(proof_choices[0]["representation"])) & source_ids),
                    "parent_ids": [], "status": "valid",
                }
    if world == "OWA":
        known = [{"text": value["text"], "representation": value["representation"]} for value in row["triples"].values()]
        known.extend(proof_details)
        valid_text = set(original_atoms) | {value["text"].rstrip(".").casefold() for value in derivations.values()}
        for record in known:
            opposite = _opposite(record["text"], record["representation"])
            if opposite and opposite.rstrip(".").casefold() not in valid_text and opposite != record["text"]:
                proposition_id = _intermediate_id(opposite)
                derivations.setdefault(proposition_id, {
                    "id": proposition_id, "text": opposite, "source_ids": [], "parent_ids": [], "status": "invalid",
                })
    if answer == "false":
        query = item["question"]
        query_id = _intermediate_id(query)
        derivations[query_id] = {
            "id": query_id, "text": query, "source_ids": sorted(supporting & source_ids),
            "parent_ids": [], "status": "invalid",
        }
    prologue = {
        "OWA": "Use open-world reasoning. Respond with True if the statement follows, False if its negation follows, or Unknown otherwise.",
        "CWA": "Use closed-world reasoning. Respond with True if the statement follows from the facts and rules, or False otherwise.",
    }
    return Sample(
        sample_id, "proofwriter", f"{prologue[world]}\nStatement: {item['question']}", [answer], evidence,
        metadata={
            "world": world, "proof_depth": item.get("QDep"), "theory_id": row["id"],
            "theory_group": group, "propositions": list(derivations.values()),
            "truth_label": answer,
        },
    )
