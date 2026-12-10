"""Official benchmark adapters and reusable, deterministic pilot/main splits."""

import ast
import csv
import json
import random
import string
from collections import Counter, defaultdict, deque
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, replace
from hashlib import file_digest
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile, is_zipfile

from .proofwriter import make_proof_sample, proof_answer
from .schema import Evidence, Sample, seed_for, stable_id


MANIFEST = "manifest.json"
SCHEMA_VERSION = 2


@dataclass(frozen=True)
class Candidate:
    id: str
    question_group: str
    stratum: tuple[str, ...]
    row: dict


@dataclass(frozen=True)
class DatasetAdapter:
    source: str
    release: str
    source_split: str
    license: str
    filename: str
    candidates: Callable[[Path], Iterable[Candidate]]
    sample: Callable[[Candidate], Sample]
    pilot_size: int = 20
    main_size: int = 100
    download_url: str = ""


def _jsonl(lines: Iterable[bytes | str]) -> Iterable[dict]:
    return (json.loads(line) for line in lines if line.strip())


def _zip_rows(source: Path, suffix: str) -> Iterable[dict]:
    with ZipFile(source) as archive:
        member = next(name for name in archive.namelist() if name.endswith(suffix) and not name.startswith("__MACOSX/"))
        with archive.open(member) as stream:
            yield from _jsonl(stream)


def _question_group(text: str) -> str:
    return stable_id(" ".join(text.casefold().split()))


def _simpleqa_candidates(source: Path) -> Iterable[Candidate]:
    with source.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            metadata = ast.literal_eval(row.get("metadata") or "{}")
            group = _question_group(row["problem"])
            yield Candidate(
                row.get("id") or group[:24], group,
                (metadata.get("topic", "unspecified"), metadata.get("answer_type", "unspecified")),
                {**row, "metadata": metadata},
            )


def _simpleqa_sample(candidate: Candidate) -> Sample:
    row = candidate.row
    answer = row["answer"]
    aliases = row["metadata"].get("aliases") or []
    return Sample(candidate.id, "simpleqa", row["problem"], [answer, *aliases], metadata=row["metadata"])


def _math_candidates(source: Path) -> Iterable[Candidate]:
    with source.open(encoding="utf-8") as stream:
        for row in _jsonl(stream):
            yield Candidate(
                row["unique_id"], _question_group(row["problem"]),
                (row["subject"], str(row["level"])), row,
            )


def _math_sample(candidate: Candidate) -> Sample:
    row = candidate.row
    metadata = {key: row[key] for key in ("solution", "subject", "level")}
    return Sample(candidate.id, "math500", row["problem"], [row["answer"]], metadata=metadata)


def _proof_candidates(source: Path) -> Iterable[Candidate]:
    for world in ("OWA", "CWA"):
        for row in _zip_rows(source, f"{world}/depth-5/meta-test.jsonl"):
            sources = row["triples"] | row["rules"]
            group = stable_id(sorted(value["text"].rstrip(".").casefold() for value in sources.values()))
            row.pop("allProofs", None)
            questions = row.pop("questions")
            for query_id, question in questions.items():
                answer = proof_answer(question["answer"])
                yield Candidate(
                    f"{world}/{row['id']}/{query_id}", group,
                    (world, str(question.get("QDep", "unproven")), answer),
                    {"world": world, "theory": row, "query": question},
                )


def _proof_sample(candidate: Candidate) -> Sample:
    row = candidate.row
    return make_proof_sample(candidate.id, row["world"], row["theory"], row["query"], candidate.question_group)


def _musique_candidates(source: Path) -> Iterable[Candidate]:
    if source.suffix == ".zip":
        rows = _zip_rows(source, "musique_ans_v1.0_dev.jsonl")
    else:
        with source.open(encoding="utf-8") as stream:
            rows = list(_jsonl(stream))
    for row in rows:
        if row.get("answerable", True):
            yield Candidate(
                row["id"], _question_group(row["question"]), (str(len(row["question_decomposition"])),), row,
            )


def _musique_sample(candidate: Candidate) -> Sample:
    row = candidate.row
    evidence = [
        Evidence(f"p{part['idx']}", f"{part['title']}: {part['paragraph_text']}", relevant=part["is_supporting"])
        for part in row["paragraphs"]
    ]
    return Sample(
        candidate.id, "musique", row["question"], [row["answer"], *row["answer_aliases"]], evidence,
        metadata={"hops": len(row["question_decomposition"]), "decomposition": row["question_decomposition"]},
    )


def _hidden_candidates(source: Path) -> Iterable[Candidate]:
    with source.open(encoding="utf-8") as stream:
        for row in json.load(stream):
            choices = row["possible_answers"]
            yield Candidate(
                str(row["id"]), str(row["id"]),
                (str(len(choices)), str(choices.index(row["correct_answer"]))), row,
            )


def _hidden_sample(candidate: Candidate) -> Sample:
    row = candidate.row
    shared = row["shared_information"]
    private = row["hidden_information"]
    rng = random.Random(seed_for("hiddenbench-source-ids-v1", candidate.id))
    source_ids = rng.sample(range(1 << 24), len(shared) + len(private))
    evidence = [
        Evidence(f"f{code:06x}", text, owner=None if index < len(shared) else index - len(shared))
        for index, (code, text) in enumerate(zip(source_ids, shared + private))
    ]
    rng.shuffle(evidence)
    choices = row["possible_answers"]
    options = "\n".join(f"{letter}. {text}" for letter, text in zip(string.ascii_uppercase, choices))
    question = f"{row['description']}\n\nOptions:\n{options}\n\nSelect one option using its exact name or letter."
    sample = Sample(
        candidate.id, "hiddenbench", question, [row["correct_answer"]], evidence,
        metadata={"scenario": row["name"], "choices": choices, "num_private": len(private)},
    )
    return assign_agents(sample, 3)


def assign_agents(sample: Sample, n_agents: int) -> Sample:
    """Assign every private item once; keep the assignment fixed across seeds and conditions."""
    if sample.dataset != "hiddenbench":
        return sample
    rng = random.Random(seed_for("hiddenbench-facts-v1", sample.id))
    private_ids = sorted(item.id for item in sample.evidence if item.owner is not None)
    slots = list(range(n_agents))
    rng.shuffle(private_ids)
    rng.shuffle(slots)
    owners = {item_id: slots[index % n_agents] for index, item_id in enumerate(private_ids)}
    return replace(sample, evidence=[replace(item, owner=owners.get(item.id)) for item in sample.evidence])


ADAPTERS = {
    "simpleqa": DatasetAdapter(
        "https://openaipublic.blob.core.windows.net/simple-evals/simple_qa_test_set.csv",
        "SimpleQA original release", "test", "MIT (evaluation code); CSV terms unspecified", "simple_qa_test_set.csv",
        _simpleqa_candidates, _simpleqa_sample,
    ),
    "math500": DatasetAdapter(
        "https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be/test.jsonl",
        "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be", "test", "MIT (upstream MATH)", "math500-test.jsonl",
        _math_candidates, _math_sample,
    ),
    "proofwriter": DatasetAdapter(
        "https://aristo-data-public.s3.amazonaws.com/proofwriter/proofwriter-dataset-V2020.12.3.zip",
        "V2020.12.3", "OWA/depth-5/test and CWA/depth-5/test", "Unspecified in cited official sources", "proofwriter.zip",
        _proof_candidates, _proof_sample,
    ),
    "musique": DatasetAdapter(
        "https://drive.google.com/file/d/1tGdADlNjWFaHLeZZGShh2IRcpO6Lv24h/view",
        "v1.0", "MuSiQue-Ans/dev", "CC-BY-4.0", "musique-v1.0.zip",
        _musique_candidates, _musique_sample,
        download_url="https://drive.usercontent.google.com/download?id=1tGdADlNjWFaHLeZZGShh2IRcpO6Lv24h&export=download&confirm=t",
    ),
    "hiddenbench": DatasetAdapter(
        "https://huggingface.co/datasets/YuxuanLi1225/HiddenBench/resolve/1e3c25b1fd798c6717f4df0463edd3825c8e37f9/benchmark.json",
        "1e3c25b1fd798c6717f4df0463edd3825c8e37f9", "train", "MIT", "hiddenbench.json",
        _hidden_candidates, _hidden_sample, pilot_size=15, main_size=50,
    ),
}


def _take_stratified(
    candidates: list[Candidate], count: int, rng: random.Random, used: set[str], balance: bool = False,
) -> list[Candidate]:
    strata = defaultdict(list)
    for candidate in candidates:
        if candidate.question_group not in used:
            strata[candidate.stratum].append(candidate)
    buckets = {}
    for key in sorted(strata):
        items = sorted(strata[key], key=lambda item: item.id)
        rng.shuffle(items)
        buckets[key] = deque(items)
    priorities = list(buckets)
    rng.shuffle(priorities)
    weights = {key: 1 if balance else len(buckets[key]) for key in buckets}
    sampled = Counter()
    selected = []
    while len(selected) < count:
        available = [key for key in priorities if buckets[key]]
        if not available:
            break
        stratum = min(available, key=lambda key: (sampled[key] + 1) / weights[key])
        candidate = buckets[stratum].popleft()
        if candidate.question_group not in used:
            selected.append(candidate)
            sampled[stratum] += 1
            used.add(candidate.question_group)
    return selected


def _split_candidates(
    candidates: list[Candidate], dataset: str, pilot: int, main: int, seed: int,
) -> dict[str, list[Candidate]]:
    rng = random.Random(seed_for("dataset-splits-v1", seed, dataset))
    used = set()
    splits = {}
    for split, count in (("pilot", pilot), ("main", main)):
        if dataset == "proofwriter":
            split_candidates = []
            for world, quota in (("OWA", (count + 1) // 2), ("CWA", count // 2)):
                pool = [row for row in candidates if row.stratum[0] == world]
                split_candidates.extend(_take_stratified(pool, quota, rng, used, balance=True))
        else:
            split_candidates = _take_stratified(candidates, count, rng, used)
        if len(split_candidates) != count:
            raise ValueError(f"{dataset} {split}: {len(split_candidates)} distinct questions available for {count} requested")
        splits[split] = sorted(split_candidates, key=lambda row: row.id)
    return splits


def _acquire(adapter: DatasetAdapter, path: Path) -> Path:
    if path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".download", delete_on_close=False) as pending:
        with urlopen(adapter.download_url or adapter.source, timeout=60) as source:
            expected_bytes = source.headers.get("Content-Length")
            copyfileobj(source, pending)
        pending.flush()
        downloaded_bytes = pending.tell()
        incomplete = not downloaded_bytes or (expected_bytes is not None and downloaded_bytes != int(expected_bytes))
        if incomplete or (path.suffix == ".zip" and not is_zipfile(pending.name)):
            raise OSError(f"Download did not contain the expected dataset file. Save {adapter.source} to {path}.")
        Path(pending.name).replace(path)
    return path


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _write(path: Path, fragments: Iterable[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete_on_close=False) as pending:
        pending.writelines(fragments)
        pending.flush()
        Path(pending.name).replace(path)


def prepare(plan: dict, data_dir: Path) -> dict:
    settings = plan.get("sampling", {})
    seed = settings.get("seed", 42)
    manifests = {}
    for dataset in plan["datasets"]:
        adapter = ADAPTERS[dataset]
        sizes = settings.get("dataset_sizes", {}).get(dataset, {})
        expected = {"pilot": sizes.get("pilot", adapter.pilot_size), "main": sizes.get("main", adapter.main_size)}
        if dataset in settings.get("full_datasets", []):
            expected["full"] = "all_source_rows"
        override = plan.get("dataset_sources", {}).get(dataset, {}).get("path")
        source = Path(override).expanduser() if override else _acquire(adapter, data_dir / "raw" / adapter.filename)
        source_stat = source.stat()
        raw_sha = _sha256(source)
        identity = {
            "schema_version": SCHEMA_VERSION, "dataset": dataset, "seed": seed,
            "source": adapter.source, "raw_path": str(source.resolve()), "revision": adapter.release,
            "source_split": adapter.source_split, "license": adapter.license, "sizes": expected,
            "raw_bytes": source_stat.st_size, "raw_mtime_ns": source_stat.st_mtime_ns,
            "download_url": adapter.download_url or adapter.source, "local_override": bool(override),
        }
        folder = data_dir / dataset
        manifest_file = folder / MANIFEST
        if manifest_file.exists():
            manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
            if (
                manifest["identity"] == identity and manifest.get("raw_sha256") == raw_sha
                and all(
                    (path := folder / f"{split}.jsonl").is_file() and _sha256(path) == manifest["splits"][split]["sha256"]
                    for split in expected
                )
            ):
                manifests[dataset] = manifest
                continue
        candidates = list(adapter.candidates(source))
        splits = _split_candidates(candidates, dataset, expected["pilot"], expected["main"], seed)
        if "full" in expected:
            splits["full"] = sorted(candidates, key=lambda row: row.id)
        manifest = {"identity": identity, "raw_sha256": raw_sha, "candidate_count": len(candidates), "splits": {}}
        for split, selected in splits.items():
            path = folder / f"{split}.jsonl"
            _write(path, (json.dumps(asdict(adapter.sample(row)), ensure_ascii=False) + "\n" for row in selected))
            manifest["splits"][split] = {
                "count": len(selected), "ids": [row.id for row in selected],
                "strata": dict(sorted(Counter(" / ".join(row.stratum) for row in selected).items())),
                "sha256": _sha256(path),
            }
        _write(manifest_file, [json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"])
        manifests[dataset] = manifest
    return manifests


def load_samples(data_dir: Path, dataset: str, split: str) -> list[Sample]:
    with (data_dir / dataset / f"{split}.jsonl").open(encoding="utf-8") as stream:
        samples = []
        for row in _jsonl(stream):
            row["evidence"] = [Evidence(**item) for item in row.get("evidence", [])]
            samples.append(Sample(**row))
    return samples
