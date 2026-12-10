"""Create a separate, frozen executable copy for the review experiment."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from shutil import copy2, copytree, ignore_patterns
import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    args = parser.parse_args()
    track = Path(__file__).resolve().parent
    project = track.parent
    runtime = args.runtime.resolve()
    runtime.mkdir(parents=True, exist_ok=False)
    copytree(project / "filibuster", runtime / "filibuster", ignore=ignore_patterns("__pycache__", "*.pyc"))
    copytree(project / "configs", runtime / "configs")
    copy2(project / "main.py", runtime / "main.py")
    plan = yaml.safe_load((track / "plan.yaml").read_text())
    smoke = {**plan, "experiment": "filibuster_accept_smoke_4090",
             "stages": [stage for stage in plan["stages"] if stage["name"].startswith("smoke_")]}
    plan["stages"] = [stage for stage in plan["stages"] if not stage["name"].startswith("smoke_")]
    for name, design in (("plan.yaml", plan), ("smoke_plan.yaml", smoke)):
        (runtime / name).write_text(json.dumps(design, indent=2) + '\n')
    copy2(track / "experiment.py", runtime / "filibuster/review_experiment.py")
    for filename in ("review_analysis.py", "test_review_track.py", "launch.py"):
        if (track / filename).is_file():
            copy2(track / filename, runtime / filename)
    runner = runtime / "filibuster/runner.py"
    source = runner.read_text()
    if source.count("from .engine import Experiment") != 1:
        raise SystemExit("The source runner no longer exposes the expected Experiment entry point.")
    source = source.replace("from .engine import Experiment",
                            "from .review_experiment import ReviewerExperiment as Experiment", 1)
    runner.write_text(source)
    # Shorter commits retain completed independent requests when a worker is interrupted.
    store = runtime / "filibuster/store.py"
    source = store.read_text()
    start = source.index("        fresh = self._generate(list(missing.values()), limit)")
    end = source.index("    def _generate(", start)
    old = source[start:end]
    transaction = old[old.index("            for key, generation in zip(missing, fresh):"):old.rindex("        return [known[key] for key in keys]")]
    transaction = transaction.replace("for key, generation in zip(missing, fresh):", "for (key, _), generation in zip(batch, fresh):", 1)
    transaction = "\n".join(line[4:] if line.startswith("    ") else line for line in transaction.splitlines())
    new = '''        pending = list(missing.items())
        for start in range(0, len(pending), limit):
            batch = pending[start:start + limit]
            fresh = self._generate([request for _, request in batch], limit)
            with self.conn:
                self._remember(known, batch, fresh)
        return [known[key] for key in keys]

    def _remember(self, known, batch, fresh):
''' + transaction + "\n\n"
    store.write_text(source[:start]+new+source[end:])
    # In this queue an idle worker may take an independent later job once all
    # earlier ready work is assigned. The explicit dependency check is unchanged.
    queue = runtime / "filibuster/queue.py"
    source = queue.read_text()
    old = "AND earlier.status IN ('pending','running')"
    if source.count(old) != 1:
        raise SystemExit("The source queue no longer exposes the expected priority barrier.")
    source = source.replace(old, """AND earlier.status='pending'
                AND (earlier.dependency IS NULL OR EXISTS (
                    SELECT 1 FROM jobs prerequisite WHERE prerequisite.id=earlier.dependency
                    AND prerequisite.status='complete'
                ))""", 1)
    queue.write_text(source)
    manifest = {str(p.relative_to(runtime)): sha256(p.read_bytes()).hexdigest()
                for p in sorted(runtime.rglob("*")) if p.is_file()}
    (runtime / "source_manifest.json").write_text(json.dumps(manifest, indent=2)+'\n')
    print(runtime)


if __name__ == "__main__":
    main()
