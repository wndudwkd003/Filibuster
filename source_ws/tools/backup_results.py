"""Create a portable, results-focused snapshot without pausing live experiments."""

import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

WORKSPACE = Path(__file__).resolve().parents[2]
EXCLUDED_DIRS = {
    ".cache", "cache", "__pycache__", ".venv", "venv", "env", "site-packages",
    ".git", ".agents", ".aws", ".codex", ".pytest_cache", "matplotlib", "locks",
    "filibuster_build", "backups",
}
EXCLUDED_SUFFIXES = (".pyc", ".pyo", ".pid", ".lock", "-wal", "-shm", "-journal")
ROOTS = (
    "methods", "paper_ws", "source_ws/main.py", "source_ws/pyproject.toml",
    "source_ws/README.md", "source_ws/EXPERIMENT_AUDIT.md",
    "source_ws/filibuster", "source_ws/reviewer_track", "source_ws/plans",
    "source_ws/configs", "source_ws/tests", "source_ws/tools",
    "source_ws/data", "source_ws/data_expanded", "source_ws/runs",
)


def timestamp():
    return datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds")


def excluded(rel):
    if any(part in EXCLUDED_DIRS for part in rel.parts):
        return True
    if rel.name.endswith(EXCLUDED_SUFFIXES):
        return True
    # Raw benchmark downloads are regenerable. Retain generated raw responses.
    return (
        len(rel.parts) >= 3
        and rel.parts[:2] in (("source_ws", "data"), ("source_ws", "data_expanded"))
        and rel.parts[2] == "raw"
    )


def copy_database(source, dest):
    with sqlite3.connect(source.resolve().as_uri()+"?mode=ro", uri=True, timeout=30) as original:
        with sqlite3.connect(dest, timeout=30) as backup:
            original.backup(backup, pages=128, sleep=0.05)
            backup.execute("PRAGMA journal_mode=DELETE")
            result = backup.execute("PRAGMA quick_check").fetchone()[0]
            if result != "ok":
                raise RuntimeError(f"SQLite backup check failed: {source}: {result}")
            if source.name == "queue.sqlite":
                return backup.execute(
                    "SELECT experiment,status,count(*) FROM jobs GROUP BY experiment,status"
                ).fetchall()
    return None


def snapshot(workspace, stage):
    start = timestamp()
    stats = {"files": 0, "sqlite_databases": 0, "relative_symlinks": 0, "bytes": 0}
    queues = {}
    omitted_links = []
    missing_files = []
    links = []

    def visit(source):
        rel = source.relative_to(workspace)
        if excluded(rel):
            return
        dest = stage / rel
        if source.is_symlink():
            links.append((source, dest))
            return
        if source.is_dir():
            dest.mkdir(parents=True, exist_ok=True)
            for child in sorted(source.iterdir()):
                visit(child)
            return
        if not source.is_file():
            return
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            if source.suffix == ".sqlite":
                inventory = copy_database(source, dest)
                stats["sqlite_databases"] += 1
                if inventory is not None:
                    queues[rel.as_posix()] = [
                        {"experiment": exp, "status": status, "jobs": n}
                        for exp, status, n in inventory
                    ]
            else:
                shutil.copy2(source, dest)
        except FileNotFoundError:
            missing_files.append(rel.as_posix())
            return
        stats["files"] += 1
        stats["bytes"] += dest.stat().st_size

    for name in ROOTS:
        p = workspace / name
        if p.exists():
            visit(p)
    # Frozen analysis snapshots link to completed immutable job directories.
    # Rewrite those links to their archived relative counterparts.
    for source, dest in links:
        target = source.resolve()
        if target.is_relative_to(workspace):
            archived = stage / target.relative_to(workspace)
            if archived.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.symlink_to(os.path.relpath(archived, dest.parent),
                                target_is_directory=archived.is_dir())
                stats["relative_symlinks"] += 1
                continue
        omitted_links.append(source.relative_to(workspace).as_posix())

    manifest = {
        "snapshot_started_kst": start,
        "snapshot_finished_kst": timestamp(),
        "workspace_layout": "Preserved relative to archive root",
        "consistency": "Each SQLite database is a transactional read-only SQLite backup including committed WAL data. Independent databases are captured sequentially. Running computations may advance during snapshot.",
        "excluded": sorted(EXCLUDED_DIRS),
        "excluded_raw_benchmark_downloads": True,
        "includes": ["source and configurations", "processed dataset panels and manifests",
                     "run results and generated responses", "analyses and figures",
                     "checkpoint and queue databases", "learned adapter weights",
                     "research notes and paper sources"],
        "stats": stats,
        "queue_status": queues,
        "omitted_links": omitted_links,
        "files_disappeared_during_copy": missing_files,
    }
    (stage/"BACKUP_MANIFEST.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False)+"\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=WORKSPACE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    output = args.output.resolve()
    if output.exists():
        parser.error("Choose a new archive filename.")
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(output.name + ".partial")
    with tempfile.TemporaryDirectory(prefix="filibuster-backup-") as tmp:
        stage = Path(tmp)/"filibuster_results"
        stage.mkdir()
        manifest = snapshot(workspace, stage)
        print(json.dumps({"snapshot": manifest["snapshot_finished_kst"],
                          **manifest["stats"]}, ensure_ascii=False), flush=True)
        compressor = f"pigz -p {args.threads} -6" if shutil.which("pigz") else "gzip -6"
        subprocess.run(["tar", "-C", str(stage.parent), "--use-compress-program="+compressor,
                        "-cf", str(partial), stage.name], check=True)
        subprocess.run(["tar", "-tzf", str(partial)], stdout=subprocess.DEVNULL, check=True)
        partial.replace(output)
        digest = hashlib.sha256()
        with output.open("rb") as handle:
            for block in iter(lambda: handle.read(1024*1024), b""):
                digest.update(block)
        sha = digest.hexdigest()
        output.with_name(output.name+".sha256").write_text(f"{sha}  {output.name}\n")
        output.with_name(output.name+".manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False)+"\n")
        print(json.dumps({"archive": str(output), "size_bytes":output.stat().st_size,
                          "sha256":sha, "verified":True}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
