"""Prepare unused ProofWriter theories for controlled access/salience experiments.

No model calls. The source rule is common to the supplied query proofs, not
asserted to be logically indispensable beyond those proofs. The distractor is
a rule outside those recorded proofs. Selection never uses model outcomes.
"""
import argparse
import json
from hashlib import file_digest
from pathlib import Path

from filibuster.data import _zip_rows
from filibuster.proofwriter import SOURCE_ID, proof_answer
from filibuster.schema import stable_id

VERSION = "access-salience-v1"


def normalized(text):
    return " ".join(text.casefold().rstrip(".").split())


def theory_group(row):
    sources = row["triples"] | row["rules"]
    return stable_id(sorted(source["text"].rstrip(".").casefold() for source in sources.values()))


def excluded_groups(data):
    groups = set()
    for split in ("pilot", "main"):
        for line in (data/"proofwriter"/f"{split}.jsonl").read_text().splitlines():
            groups.add(json.loads(line)["metadata"]["theory_group"])
    for split in ("train", "validation"):
        for line in (data/"parametric_training"/f"{split}.jsonl").read_text().splitlines():
            row = json.loads(line)
            if row["dataset"] == "proofwriter":
                groups.add(row["document_group"])
    return groups


def rule_pair(row, query, group):
    proofs = query.get("proofsWithIntermediates") or []
    if not proofs:
        return None
    support = [set(SOURCE_ID.findall(proof["representation"])) for proof in proofs]
    common = set.intersection(*support)
    union = set.union(*support)
    rules = row["rules"]
    targets = sorted(common & set(rules))
    distractors = sorted(set(rules) - union)
    pairs = [(a,b) for a in targets for b in distractors
             if normalized(rules[a]["text"]) != normalized(rules[b]["text"])]
    if not pairs:
        return None
    # Prefer comparable text lengths. Exact chat-template matching is an execution gate.
    return min(pairs,key=lambda p:(abs(len(rules[p[0]]["text"].split())-len(rules[p[1]]["text"].split())),
                                    stable_id(VERSION,group,*p)))


def make_case(row, query_id, query, group):
    answer = proof_answer(query["answer"])
    if answer not in ("true","false"):
        return None
    pair = rule_pair(row,query,group)
    if pair is None:
        return None
    a,b = pair
    sources = row["triples"] | row["rules"]
    texts = {key: value["text"] for key,value in sources.items()}
    if normalized(texts[a]) in {normalized(t) for k,t in texts.items() if k != a}:
        return None
    if normalized(texts[b]) in {normalized(t) for k,t in texts.items() if k != b}:
        return None
    labels = {key:"n"+stable_id(VERSION,group,key)[:10] for key in texts}
    def note(key):
        return f"[{labels[key]}] {texts[key]}"
    return {"id":f"OWA/{row['id']}/{query_id}", "theory_group":group,
            "question":"Use open-world reasoning. Answer True, False or Unknown.\nStatement: "+query["question"],
            "answer":answer, "target":note(a), "distractor":note(b),
            "background":"\n".join(note(key) for key in sorted(texts,key=lambda k:labels[k]) if key not in pair),
            "target_original_id":a,"distractor_original_id":b,
            "target_definition":"rule in every supplied query proof",
            "distractor_definition":"rule outside every supplied query proof",
            "proof_depth":query.get("QDep")}


def prepare(data, output):
    excluded=excluded_groups(data)
    by_group={}
    for row in _zip_rows(data/"raw"/"proofwriter.zip","OWA/depth-5/meta-test.jsonl"):
        group=theory_group(row)
        if group in excluded:
            continue
        cases=[case for key,query in row["questions"].items() if (case:=make_case(row,key,query,group))]
        if not cases:
            continue
        case=min(cases,key=lambda c:stable_id(VERSION,c["id"]))
        if group not in by_group or stable_id(VERSION,case["id"]) < stable_id(VERSION,by_group[group]["id"]):
            by_group[group]=case
    output.mkdir(parents=True,exist_ok=True)
    selected={"dev":[],"confirmation":[]}
    for answer in ("true","false"):
        ordered=sorted((c for c in by_group.values() if c["answer"]==answer),key=lambda c:stable_id(VERSION,c["theory_group"]))
        selected["dev"]+=ordered[:10]
        selected["confirmation"]+=ordered[10:60]
    hashes={}
    for split,cases in selected.items():
        file=output/f"{split}.jsonl"
        file.write_text("".join(json.dumps(c,ensure_ascii=False)+"\n" for c in cases))
        with file.open("rb") as stream:
            hashes[split]=file_digest(stream,"sha256").hexdigest()
    report={"version":VERSION,"source":"OWA/depth-5/meta-test.jsonl","excluded_groups":len(excluded),
            "candidate_groups":len(by_group),"model_outputs_used":False,"sha256":hashes,
            "splits":{split:{a:sum(c["answer"]==a for c in cases) for a in ("true","false")} for split,cases in selected.items()},
            "next_gate":"tokenizer-matched prompts and technical smoke; this is not an executed result"}
    (output/"manifest.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=Path("data_expanded"))
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    prepare(args.data,args.output)
