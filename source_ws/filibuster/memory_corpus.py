"""Prepare adaptation data from official training archives and audit evaluation overlap."""

import json
from hashlib import file_digest
from pathlib import Path

from .data import _jsonl, _question_group, _zip_rows
from .schema import stable_id
from .store import write_json, write_jsonl


TRAIN_MEMBERS = {
    "proofwriter": ("proofwriter.zip", ("OWA/depth-5/meta-train.jsonl", "CWA/depth-5/meta-train.jsonl")),
    "musique": ("musique-v1.0.zip", ("musique_ans_v1.0_train.jsonl",)),
}


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def evaluation_keys(data):
    keys = {name: set() for name in ("proof_theories", "musique_items", "musique_questions", "musique_passages")}
    files = []
    for dataset in TRAIN_MEMBERS:
        for path in sorted((data / dataset).glob("*.jsonl")):
            if path.stem not in ("pilot", "main", "full"):
                continue
            files.append({"file": str(path), "sha256": sha256(path)})
            with path.open(encoding="utf-8") as stream:
                for row in _jsonl(stream):
                    if dataset == "proofwriter":
                        keys["proof_theories"].add(row["metadata"]["theory_group"])
                    else:
                        keys["musique_items"].add(row["id"])
                        keys["musique_questions"].add(_question_group(row["question"]))
                        keys["musique_passages"].update(_question_group(source["text"]) for source in row["evidence"])
    if not keys["proof_theories"] or not keys["musique_items"]:
        raise SystemExit("Prepare the frozen ProofWriter and MuSiQue evaluation panels before preparing memory training.")
    return keys, files


def training_examples(dataset, raw, excluded):
    archive, members = TRAIN_MEMBERS[dataset]
    for member in members:
        for row in _zip_rows(raw / archive, member):
            if dataset == "proofwriter":
                sources = row["triples"] | row["rules"]
                group = stable_id(sorted(source["text"].rstrip(".").casefold() for source in sources.values()))
                if group in excluded["proof_theories"]:
                    continue
                notes = [(identifier, value["text"]) for identifier, value in sources.items()]
                item_id = row["id"]
            else:
                if (row["id"] in excluded["musique_items"]
                        or _question_group(row["question"]) in excluded["musique_questions"]):
                    continue
                group = _question_group(row["question"])
                notes = [(f"p{part['idx']}", f"{part['title']}: {part['paragraph_text']}") for part in row["paragraphs"]]
                notes = [(identifier, text) for identifier, text in notes
                         if _question_group(text) not in excluded["musique_passages"]]
                item_id = row["id"]
            if len(notes) < 3:
                continue
            label, content = notes[0]
            yield {
                "id": f"{dataset}:{item_id}", "dataset": dataset, "document_group": group,
                "source_member": member, "source_split": "train",
                "history": "\n".join(f"[{identifier}] {text}" for identifier, text in notes),
                "query": f"\nRecover the text from source [{label}].\n",
                "target": content,
            }


def prepare_memory_corpus(data: Path, destination: Path, per_dataset: int) -> Path:
    excluded, evaluation = evaluation_keys(data)
    corpus = {"train": [], "validation": []}
    groups = set()
    archives = []
    for dataset, (archive, members) in TRAIN_MEMBERS.items():
        archives.append({"file": str(data / "raw" / archive), "sha256": sha256(data / "raw" / archive), "members": members})
        quota = {"train": per_dataset, "validation": max(1, per_dataset // 8)}
        for row in training_examples(dataset, data / "raw", excluded):
            group = row["document_group"]
            split = "validation" if int(group[:8], 16) % 8 == 0 else "train"
            if group not in groups and quota[split] > 0:
                corpus[split].append(row)
                groups.add(group)
                quota[split] -= 1
            if not any(quota.values()):
                break
        if any(quota.values()):
            raise SystemExit(f"Insufficient nonoverlapping {dataset} train material for the requested corpus size.")
    outputs = {}
    for split, examples in corpus.items():
        path = destination / f"{split}.jsonl"
        write_jsonl(path, sorted(examples, key=lambda row: stable_id("parametric-memory-corpus-v1", row["id"])))
        outputs[split] = {"file": path.name, "rows": len(examples), "sha256": sha256(path)}
    manifest = destination / "manifest.json"
    write_json(manifest, {
        "source": "official_training_archives", "archives": archives, "excluded_evaluation_splits": evaluation,
        "outputs": outputs,
    })
    return manifest
