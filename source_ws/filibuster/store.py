import importlib.metadata
import json
import os
import platform
import shutil
import sqlite3
import subprocess
import tempfile
import zlib
from dataclasses import asdict
from pathlib import Path

from .prompts import VERSION
from .reporting import collect_metrics
from .schema import Generation, Request, stable_id


def atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        handle.write(content)
        temporary = Path(handle.name)
    temporary.replace(path)


def write_json(path: Path, value) -> None:
    atomic_write(path, json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        temporary = Path(handle.name)
    temporary.replace(path)


def open_db(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=60)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=60000")
    return conn


def pack(value) -> bytes:
    return zlib.compress(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode(), 1)


def unpack(blob: bytes):
    return json.loads(zlib.decompress(blob))


class RunStore:
    def __init__(self, path: Path):
        self.path = path
        self.conn = open_db(path / "checkpoints.sqlite")
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS checkpoints (
                kind TEXT, item TEXT, step INTEGER, payload BLOB,
                PRIMARY KEY (kind, item, step)
            ) WITHOUT ROWID
        """)

        self.conn.execute("CREATE INDEX IF NOT EXISTS step_index ON checkpoints (kind, step)")
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS checkpoint_summary (
                kind TEXT, step INTEGER, items INTEGER, metrics TEXT,
                PRIMARY KEY (kind, step)
            ) WITHOUT ROWID
        """)

    def read(self, kind: str, item: str, step: int):
        row = self.conn.execute(
            "SELECT payload FROM checkpoints WHERE kind=? AND item=? AND step=?", (kind, item, step),
        ).fetchone()
        return unpack(row[0]) if row else None

    def steps(self, kind: str, step: int) -> dict:
        rows = self.conn.execute("SELECT item,payload FROM checkpoints WHERE kind=? AND step=?", (kind, step))
        return {item: unpack(payload) for item, payload in rows}

    def records(self, kind: str):
        rows = self.conn.execute(
            "SELECT item, step, payload FROM checkpoints WHERE kind=? ORDER BY item, step", (kind,),
        )
        for item, step, payload in rows:
            yield item, step, unpack(payload)

    def write(self, kind: str, step: int, records: dict) -> None:
        if not records:
            return
        with self.conn:
            inserted = self.conn.executemany(
                "INSERT INTO checkpoints VALUES (?,?,?,?) ON CONFLICT DO NOTHING",
                [(kind, item, step, pack(data)) for item, data in records.items()],
            ).rowcount
            count = self.conn.execute(
                "SELECT count(*) FROM checkpoints WHERE kind=? AND step=?", (kind, step),
            ).fetchone()[0]
            values = records if count == inserted == len(records) else self.steps(kind, step)
            self.conn.execute(
                "INSERT OR REPLACE INTO checkpoint_summary VALUES (?,?,?,?)",
                (kind, step, count, json.dumps(collect_metrics(kind, values.values()))),
            )

    def close(self) -> None:
        self.conn.close()


class CachedBackend:
    def __init__(self, backend, path: Path, namespace: str, batch_size: int, runtime: dict):
        self.backend = backend
        self.namespace = namespace
        self.batch_size = batch_size
        self.phase_batches = runtime.get("phase_batches", {})
        self.mode = runtime.get("cache", "all")
        self.conn = open_db(path)
        self.conn.execute("CREATE TABLE IF NOT EXISTS generations (id TEXT PRIMARY KEY, payload BLOB) WITHOUT ROWID")
        self.max_model_len = backend.max_model_len
        self.count = backend.count
        self.count_text = backend.count_text
        self.clip = backend.clip

    def generate(
        self, requests: list[Request], *, reuse: bool = True, phase: str = "default",
        batch_size: int | None = None, use_cache: bool = True, input_tokens_max: int = 0,
    ) -> list[Generation]:
        limit = batch_size if batch_size is not None else self.phase_batches.get(phase, self.batch_size)
        if requests and input_tokens_max >= 32768:
            capacity = self.backend.capacity().get("kv_cache_size_tokens")
            if capacity:
                longest = input_tokens_max + max(request.max_tokens for request in requests)
                limit = min(limit, max(1, capacity // longest))
        if not use_cache or self.mode == "none" or (self.mode == "initial" and not reuse):
            return self._generate(requests, limit)
        keys = []
        for request in requests:
            settings = asdict(request)
            if not request.structured_json:
                del settings["structured_json"]
            if not request.recall_json:
                del settings["recall_json"]
            keys.append(stable_id(self.namespace, VERSION, settings))
        known = {}
        missing = {}
        for key, request in zip(keys, requests):
            if key in known or key in missing:
                continue
            row = self.conn.execute("SELECT payload FROM generations WHERE id=?", (key,)).fetchone()
            if row:
                data = unpack(row[0])
                data["extra"] = {**data.get("extra", {}), "cached": True}
                known[key] = Generation(**data)
            else:
                missing[key] = request
        fresh = self._generate(list(missing.values()), limit)
        with self.conn:
            for key, generation in zip(missing, fresh):
                known[key] = generation
                if not generation.output_tokens or generation.finish_reason in ("context_overflow", "generation_error", "error", "abort"):
                    continue
                inserted = self.conn.execute(
                    "INSERT OR IGNORE INTO generations VALUES (?,?)", (key, pack(asdict(generation))),
                ).rowcount
                if not inserted:
                    # A second worker may have generated the same request while this batch was in flight.
                    saved = self.conn.execute("SELECT payload FROM generations WHERE id=?", (key,)).fetchone()
                    data = unpack(saved[0])
                    data["extra"].update(cached=True, concurrent_cache_write=True)
                    known[key] = Generation(**data)
        return [known[key] for key in keys]

    def _generate(self, requests, limit):
        result = []
        for start in range(0, len(requests), limit):
            batch = requests[start:start + limit]
            pending = self.backend.generate([request for request in batch if request.context_overflow is None])
            ready = iter(pending)
            result.extend(
                next(ready) if request.context_overflow is None else Generation(
                    "", request.context_overflow, 0, "context_overflow", extra={"context_policy_overflow": True},
                )
                for request in batch
            )
        return result

    def close(self):
        self.conn.close()


def environment() -> dict:
    packages = [
        "torch", "vllm", "transformers", "huggingface-hub", "accelerate", "peft", "numpy",
        "scipy", "pandas", "pyarrow", "matplotlib", "statsmodels", "math-verify", "llmlingua", "lm-format-enforcer",
    ]
    distributions = {dist.metadata["Name"].lower(): dist.version for dist in importlib.metadata.distributions()}
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True) if shutil.which("git") else None
    gpu = subprocess.run([
        "nvidia-smi", "--query-gpu=index,uuid,name,memory.total,driver_version", "--format=csv,noheader",
    ], capture_output=True, text=True) if shutil.which("nvidia-smi") else None
    sources = Path(__file__).resolve().parent
    source_digest = stable_id([(path.name, path.read_text(encoding="utf-8")) for path in sorted(sources.glob("*.py"))])
    return {
        "python": platform.python_version(), "platform": platform.platform(), "prompt_version": VERSION,
        "source_sha256": source_digest,
        "git_commit": git.stdout.strip() if git and git.returncode == 0 else None,
        "gpu": gpu.stdout.strip().splitlines() if gpu and gpu.returncode == 0 else [],
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "packages": {package: distributions.get(package) for package in packages},
    }
