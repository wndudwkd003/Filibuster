import argparse
import json
from pathlib import Path

from filibuster.config import ALL_DATASETS, PROJECT, merge, planned_jobs, read_plan, requested_datasets
from filibuster import queue


def plan_argument(parser):
    parser.add_argument("--plan", type=Path, required=True)


def experiment_argument(parser, required=False):
    parser.add_argument("--experiment", required=required)


def main():
    parser = argparse.ArgumentParser(description="FILIBUSTER experiment runner")
    parser.add_argument("--data-dir", type=Path, default=PROJECT / "data")
    parser.add_argument("--runs-dir", type=Path, default=PROJECT / "runs")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Prepare and freeze disjoint dataset splits")
    plan_argument(prepare)
    prepare.add_argument("--datasets", choices=ALL_DATASETS, nargs="+")
    plan_argument(commands.add_parser("plan", help="Preview stage order and job counts"))
    inspect = commands.add_parser("analyze", help="Analyze experiment checkpoints and exported metrics")
    experiment_argument(inspect, required=True)
    report = commands.add_parser("report", help="Refresh concise progress, performance and findings")
    experiment_argument(report, required=True)
    scientific_review = commands.add_parser("review", help="Write a research review with matched item-level evidence")
    experiment_argument(scientific_review, required=True)
    profile = commands.add_parser("profile", help="Export model/phase batch sizes measured by a completed smoke run")
    experiment_argument(profile, required=True)
    generation_profile = commands.add_parser("generation-profile", help="Choose a verified output cap for each model and dataset")
    experiment_argument(generation_profile, required=True)
    review = commands.add_parser("review-simpleqa", help="Export or join independent factual review labels")
    experiment_argument(review, required=True)
    review.add_argument("--labels", type=Path)
    review.add_argument("--judge-revision")
    run = commands.add_parser("run", help="Run queued work for an experiment")
    experiment_argument(run, required=True)
    run.add_argument("--gpus")
    run.add_argument("--no-report", action="store_true", help="Use the report from an existing launcher for this experiment")
    actions = commands.add_parser("queue", help="Manage persistent jobs").add_subparsers(dest="action", required=True)
    add = actions.add_parser("add")
    plan_argument(add)
    add.add_argument("--batch-profile", type=Path)
    add.add_argument("--generation-profile", type=Path, action="append")
    launch = actions.add_parser("start")
    experiment_argument(launch)
    launch.add_argument("--gpus")
    for action in ("status", "errors", "retry"):
        experiment_argument(actions.add_parser(action))
    actions.add_parser("pause")
    actions.add_parser("resume")
    worker = commands.add_parser("_worker", help=argparse.SUPPRESS)
    worker.add_argument("--gpus", required=True)
    experiment_argument(worker)
    session = commands.add_parser("_session", help=argparse.SUPPRESS)
    session.add_argument("--job", required=True)
    session.add_argument("--worker", required=True)
    experiment_argument(session)
    args = parser.parse_args()
    root = args.runs_dir.resolve()
    data = args.data_dir.resolve()
    if args.command in ("prepare", "plan"):
        plan = read_plan(args.plan)
        if args.command == "prepare":
            from filibuster.data import prepare

            datasets = args.datasets or requested_datasets(plan)
            manifests = prepare({**plan, "datasets": datasets}, data)
            for dataset, manifest in manifests.items():
                print(dataset, {split: rows["count"] for split, rows in manifest["splits"].items()})
        else:
            from collections import Counter

            jobs = planned_jobs(plan)
            for (priority, stage, mode), count in Counter((job["priority"], job["stage"], job["mode"]) for job in jobs).items():
                print(f"{priority:3}  {stage:<25} {mode:<13} {count:4}")
            print(f"{len(jobs)} jobs")
    elif args.command == "analyze":
        from filibuster.analysis import analyze
        from filibuster.reporting import write_report
        from filibuster.review import write_review

        analyze(root / args.experiment)
        write_report(root, args.experiment)
        write_review(root, args.experiment, data)
    elif args.command == "report":
        from filibuster.reporting import write_report

        print(write_report(root, args.experiment))
    elif args.command == "review":
        from filibuster.review import write_review

        print(write_review(root, args.experiment, data))
    elif args.command == "profile":
        from filibuster.benchmark import export_profile

        export_profile(root / args.experiment)
    elif args.command == "generation-profile":
        from filibuster.generation_quality import generation_profile

        print(generation_profile(root / args.experiment))
    elif args.command == "review-simpleqa":
        from filibuster.judging import review_simpleqa

        if bool(args.labels) != bool(args.judge_revision):
            parser.error("--labels and --judge-revision must be used together")
        review_simpleqa(root / args.experiment, data, args.labels, args.judge_revision)
    elif args.command == "run" or (args.command == "queue" and args.action == "start"):
        queue.start(root, data, args.experiment, args.gpus, report=not getattr(args, "no_report", False))
        statuses = queue.statuses(root, args.experiment)
        for row in statuses:
            print(json.dumps(row, ensure_ascii=False))
        if not statuses or any(row["status"] != "complete" for row in statuses):
            raise SystemExit(1)
    elif args.command == "_worker":
        queue.worker(root, data, args.gpus, args.experiment)
    elif args.command == "_session":
        from filibuster.runner import session

        session(root, data, args.job, args.worker, args.experiment)
    elif args.action == "add":
        plan = read_plan(args.plan)
        if args.batch_profile:
            profile = queue.json_file(args.batch_profile)
            models = queue.json_file(PROJECT / "configs/models.json")
            if (profile.get("format") != "filibuster-batch-profile-v1"
                    or profile["backend"] != plan["resources"]["backend"]):
                raise SystemExit("The batch profile format or backend does not match this plan.")
            if any(models[model]["revision"] != revision for model, revision in profile["model_revisions"].items()):
                raise SystemExit("The batch profile model revisions do not match this workspace.")
            plan = merge(plan, {"resources": profile["resources"]})
            plan["resources"]["profile_devices"] = profile["devices"]
        if args.generation_profile:
            from filibuster.generation_quality import calibrated_settings

            plan["generation_profiles"] = calibrated_settings(plan, args.generation_profile, data)
        count = queue.enqueue(root, data, plan)
        print(f"{count} planned jobs registered.")
    elif args.action in ("pause", "resume"):
        queue.set_pause(root, args.action == "pause")
    elif args.action == "retry":
        print(f"{queue.retry(root, args.experiment)} jobs reset.")
    else:
        rows = queue.statuses(root, args.experiment) if args.action == "status" else queue.errors(root, args.experiment)
        for row in rows:
            print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
