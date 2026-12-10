"""Export standalone SimpleQA adjudication tasks from frozen experiment results."""

import json

from .data import load_samples
from .evaluation import simpleqa_review_results, simpleqa_review_tasks
from .store import write_jsonl


def rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def review_simpleqa(run, data, labels_path, judge_revision):
    recorded = [
        row
        for name in ("rounds", "baselines", "interventions")
        for path in sorted(run.glob(f"jobs/*/metrics/{name}.jsonl"))
        for row in rows(path)
        if row["dataset"] == "simpleqa" and not (row.get("overflow_calls") or row.get("generation_error_calls"))
    ]
    if not recorded:
        raise SystemExit(f"No completed SimpleQA predictions under {run}.")
    samples = [
        sample
        for split in sorted({row["split"] for row in recorded})
        for sample in load_samples(data, "simpleqa", split)
    ]
    output = run / "analysis"
    tasks = simpleqa_review_tasks(samples, recorded)
    review_path = output / "simpleqa_review_tasks.jsonl"
    write_jsonl(review_path, tasks)
    print(f"{len(tasks)} unique SimpleQA review prompts in {review_path}")
    if labels_path is None:
        return
    labels = {row["review_id"]: row["label"] for row in rows(labels_path)}
    result_path = output / "simpleqa_review_results.jsonl"
    write_jsonl(result_path, simpleqa_review_results(samples, tasks, labels, judge_revision=judge_revision))
    print(f"Independent judge labels joined in {result_path}")
