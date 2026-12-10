"""Compact progress and interim results from committed checkpoints."""

import csv
import json
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path


LABELS = {"debate": "토론", "information": "정보 추적", "branches": "개입", "baseline": "기준선", "smoke": "스모크"}
ACCURACY = ("correct", "em", "f1", "agreement")


def failed(row):
    return any(row.get(field) for field in ("overflow_calls", "generation_error_calls", "before_execution_failed"))


def collect_metrics(kind, records):
    totals = defaultdict(dict)

    def add(group, key, value):
        if isinstance(value, (int, float)):
            stat = totals[group].setdefault(key, [0.0, 0])
            stat[0] += value
            stat[1] += 1

    def outcomes(group, row, metrics):
        add(group, "execution_failures", int(failed(row)))
        if not failed(row):
            for key in metrics:
                add(group, key, row.get(key))
        for key in ("model_calls", "input_tokens", "output_tokens", "parse_failures", "truncated_calls"):
            add(group, key, row.get(key))

    for record in records:
        if kind == "debate":
            outcomes("debate", record["metrics"], ACCURACY)
        elif kind == "baseline":
            for name, row in record["scores"].items():
                outcomes(name, row, ACCURACY)
        elif kind == "branches":
            control = record.get("continue", {}).get("metrics")
            for action, branch in record.items():
                row = branch["metrics"]
                outcomes(action, row, ("correct", "utility"))
                if control and not failed(control) and not failed(row):
                    add(action, "vs_continue", int(row["correct"]) - int(control["correct"]))
        elif kind == "information":
            for row in record["transitions"]:
                if row.get("scope") == "group":
                    for key in ("retention", "gain", "private_sharing_rate"):
                        add("information", key, row.get(key))
            for row in record["probes"]:
                add("information", "recall_rate", row.get("recall_rate"))
    return totals


def planned_units(job, sample_count):
    mode = job["mode"]
    rounds = job["debate"]["max_rounds"]
    units = {}
    if mode == "smoke":
        return {"smoke": 1}
    if mode == "debate":
        units["debate"] = sample_count * (rounds + 1)
    if mode == "offline" or (mode == "debate" and job["dataset"] in job["information"].get("datasets", [])):
        units["information"] = sample_count * (rounds + 1)
    branches = job["interventions"]
    if mode in ("debate", "interventions") and branches["actions"]:
        units["branches"] = sample_count * len({step for step in branches["rounds"] if step <= rounds})
    if mode == "baselines":
        last = max((step for step in job["debate"]["checkpoints"] if step <= rounds), default=0)
        units["baseline"] = sample_count * (last + 1)
    return {phase: count for phase, count in units.items() if count}


def stored_steps(path):
    if not path.is_file():
        return []
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True, timeout=5)) as conn:
        ready = conn.execute("SELECT 1 FROM sqlite_master WHERE name='checkpoint_summary'").fetchone()
        if not ready:
            return []
        return [(kind, step, count, json.loads(metrics)) for kind, step, count, metrics in conn.execute(
            "SELECT kind,step,items,metrics FROM checkpoint_summary ORDER BY kind,step"
        )]


def format_metric(name, stat):
    total, units = stat
    if not units:
        return "—"
    value = total / units
    if name in ("utility", "vs_continue"):
        return f"{100 * value:+.1f} pp"
    if name in ACCURACY or name in ("retention", "recall_rate", "private_sharing_rate"):
        return f"{value:.1%}"
    return f"{value:.2f}"


def findings(run: Path):
    path = run / "analysis" / "paired_tests.csv"
    if not path.is_file():
        return ["대응 분석이 끝나면 Holm 보정을 통과한 대조를 여기에 표시합니다."]
    with path.open(encoding="utf-8") as handle:
        significant = [
            row for row in csv.DictReader(handle)
            if row.get("p_holm") and row.get("ci_low") and row.get("ci_high")
            and float(row["p_holm"]) < 0.05
            and (float(row["ci_low"]) > 0 or float(row["ci_high"]) < 0)
        ]
    significant.sort(key=lambda row: float(row["p_holm"]))
    if not significant:
        return ["현재 분석에서 Holm 보정 후 기준을 통과한 대조가 없습니다."]
    lines = []
    for row in significant[:8]:
        delta = float(row["effect"]) * 100
        low, high = float(row["ci_low"]) * 100, float(row["ci_high"]) * 100
        n = row.get("paired_items", "—")
        lines.append(
            f"- {row['model']} · {row['dataset']} · {row.get('context') or '—'} · R{row['round']} · "
            f"{row['candidate']} 대비 기준 {row['reference']} · {delta:+.1f} pp "
            f"[{low:+.1f}, {high:+.1f}] · Holm p={float(row['p_holm']):.3g}, 문항 {n}개"
        )
    if len(significant) > len(lines):
        lines.append(f"전체 {len(significant)}개 대조는 [paired_tests.csv](analysis/paired_tests.csv)에 있습니다.")
    return lines


def write_report(root, experiment):
    from .queue import connect, json_file, paused
    from .store import atomic_write

    run = (root / experiment).resolve()
    if not (run / "config.json").is_file():
        raise SystemExit(f"Unknown experiment {experiment}.")
    manifest = json_file(run / "manifest.json")
    plan = json_file(run / "config.json")
    with closing(connect(root)) as conn:
        queue_paused = paused(conn)
        jobs = conn.execute("SELECT id,config,status,worker,error FROM jobs WHERE experiment=? ORDER BY priority,rowid", (experiment,)).fetchall()

    counts = Counter(row["status"] for row in jobs)
    stages = defaultdict(Counter)
    live, errors = [], []
    performance = defaultdict(dict)
    for row in jobs:
        job = json.loads(row["config"])
        status = row["status"]
        by_stage = stages[job["stage"]]
        by_stage[status] += 1
        dataset = job["dataset"]
        available = manifest.get(dataset, {}).get("splits", {}).get(job["split"], {})
        sample_count = available.get("count", len(available.get("ids", [])))
        if job.get("sample_limit") is not None:
            sample_count = min(sample_count, job["sample_limit"])
        path = run / "jobs" / row["id"]
        steps = stored_steps(path / "checkpoints.sqlite") if status != "pending" or path.exists() else []
        expected = planned_units(job, sample_count)
        observed = Counter()
        for phase, step, items, metrics in steps:
            observed[phase] += items
            for arm, outcomes in metrics.items():
                key = (job["stage"], job["model"], dataset, job["context"], job["variant"], phase, arm)
                entry = performance[key].setdefault(step, {"seeds": set(), "units": 0, "metrics": {}})
                entry["seeds"].add(job["seed"])
                entry["units"] += items
                for name, (total, n) in outcomes.items():
                    target = entry["metrics"].setdefault(name, [0.0, 0])
                    target[0] += total
                    target[1] += n
        if status == "complete" and job["mode"] == "smoke":
            observed["smoke"] = 1
        by_stage["expected_units"] += sum(expected.values())
        by_stage["completed_units"] += sum(min(count, observed[phase]) for phase, count in expected.items())
        label = f"{job['model']} · {dataset} · {job['context']} · 시드 {job['seed']}"
        if status == "running":
            phase = next((phase for phase, total in expected.items() if observed[phase] < total), "")
            if not steps and not (path / "config.json").is_file():
                detail = "모델 로딩"
            elif phase:
                latest = max((step for kind, step, _, _ in steps if kind == phase), default=None)
                round_label = f", R{latest} 커밋" if latest is not None else ""
                detail = f"{LABELS[phase]} {observed[phase]}/{expected[phase]}{round_label}"
            else:
                detail = "결과 내보내기"
            live.append(f"- {row['worker']} · {label} · {detail}")
        if status in ("failed", "blocked"):
            message = " ".join((row["error"] or "").split())[:260]
            errors.append(f"- {label} · {status} · {message}")

    planned = sum(stage["expected_units"] for stage in stages.values())
    committed = sum(stage["completed_units"] for stage in stages.values())
    percent = committed / planned if planned else 0
    mode = plan["resources"]["backend"]
    execution = f"{mode} · {plan['resources'].get('report_label', experiment)}"
    lines = [
        f"# 진행 상황 · {experiment}", "", f"- 실행 조건 {execution}",
        f"- 작업 {counts['complete']}/{len(jobs)} 완료 · 실행 {counts['running']} · 대기 {counts['pending']} · 실패/차단 {counts['failed'] + counts['blocked']}",
        f"- 진행량 {committed:,}/{planned:,} ({percent:.1%}). 문항별 토론·정보 추적·개입·기준선 체크포인트의 커밋 수를 합산합니다.",
    ]
    if queue_paused:
        lines.append("- 큐가 일시 정지 상태입니다.")
    blocker = run / "launch_blocker.txt"
    if blocker.is_file():
        lines.append(f"- 시작 차단 · {blocker.read_text().strip()}")
    lines += ["", "| 단계 | 완료 작업 | 커밋 | 실행 | 실패/차단 |", "|---|---:|---:|---:|---:|"]
    lines.extend(
        f"| {stage} | {status['complete']}/{sum(status[key] for key in ('complete','pending','running','failed','blocked'))}"
        f" | {status['completed_units']:,}/{status['expected_units']:,} | {status['running']} | {status['failed'] + status['blocked']} |"
        for stage, status in stages.items()
    )
    lines += ["", "## 현재 실행", "", *(live or ["실행 중으로 등록된 작업이 없습니다."])]
    if errors:
        lines += ["", "## 조치가 필요한 오류", "", *errors[:12]]
        if len(errors) > 12:
            lines.append(f"전체 {len(errors)}건은 queue errors에서 확인할 수 있습니다.")
    result_notes = findings(run) if counts["complete"] == len(jobs) else ["계획한 작업 완료 후 대응 분석 결과를 표시합니다."]
    lines += ["", "## 검정에서 확인한 주요 결과", "", *result_notes, "", "[실험별 성능과 관찰](performance.md)"]
    atomic_write(run / "progress.md", "\n".join(lines) + "\n")

    metrics_lines = [
        f"# 실험별 성능 · {experiment}", "",
        "진행 중 값은 현재 커밋된 문항·시드의 기술통계입니다. 비교 판단에는 전체 문항의 대응 분석을 사용합니다.", "",
        "| 단계 | 모델 | 데이터 | 조건 | 지표 | 라운드 | 문항×시드 | 시드 | 값 |",
        "|---|---|---|---|---|---|---:|---:|---:|---|",
    ]
    wanted = {
        "debate": ("correct", "f1", "agreement"), "baseline": ("correct",),
        "branches": ("correct", "utility", "vs_continue"), "information": ("retention", "recall_rate", "private_sharing_rate", "gain"),
    }
    labels = {
        "correct": "정확도", "f1": "F1", "agreement": "합의", "utility": "개입 전후",
        "vs_continue": "추가 토론 대비", "retention": "보존", "recall_rate": "회상",
        "private_sharing_rate": "비공개 공유", "gain": "검증 근거 획득",
    }
    for key, checkpoints in sorted(performance.items()):
        stage, model, dataset, context, variant, phase, arm = key
        condition = context if variant == "default" else f"{context} / {variant}"
        if phase in ("baseline", "branches"):
            condition = f"{condition} / {arm}"
        for metric in wanted[phase]:
            available = [step for step, entry in checkpoints.items() if metric in entry["metrics"]]
            if not available:
                continue
            step = max(available)
            entry = checkpoints[step]
            stat = entry["metrics"][metric]
            value = format_metric(metric, stat)
            n = entry["units"] if metric == "recall_rate" else stat[1]
            metrics_lines.append(f"| {stage} | {model} | {dataset} | {condition} | {labels[metric]} | R{step} | {n} | {len(entry['seeds'])} | {value} |")
    if not performance:
        metrics_lines += ["", "커밋된 실험 성능이 없습니다."]
    metrics_lines += ["", "## 현재 관찰", ""]
    for phase, metric, label in (
        ("debate", "correct", "첫 라운드에서 최신 공통 라운드까지 정확도 변화"),
        ("branches", "vs_continue", "동일 문항에서 추가 토론 대비 개입 차이"),
    ):
        observations = []
        for key, checkpoints in performance.items():
            stage, model, dataset, condition, variant, kind, arm = key
            if kind != phase or arm in ("continue", "oracle_replay", "placebo_replay"):
                continue
            steps = [step for step, entry in checkpoints.items() if metric in entry["metrics"]]
            if not steps:
                continue
            last = max(steps)
            latest = checkpoints[last]
            total, n = latest["metrics"][metric]
            if phase == "debate":
                if 0 not in steps or last == 0:
                    continue
                first_total, first_n = checkpoints[0]["metrics"][metric]
                if latest["seeds"] != checkpoints[0]["seeds"] or first_n != n:
                    continue
                delta = total / n - first_total / first_n
            else:
                delta = total / n
            if delta:
                observations.append((abs(delta), f"{model} · {dataset} · {condition} · {arm} · R{last} · {delta * 100:+.1f} pp, n={n}"))
        if observations:
            metrics_lines.append(f"- {label}. " + "; ".join(text for _, text in sorted(observations, reverse=True)[:3]))
    if metrics_lines[-1] == "":
        metrics_lines.append("비교 가능한 관찰이 커밋되면 여기에 표시합니다.")
    atomic_write(run / "performance.md", "\n".join(metrics_lines) + "\n")
    return run / "progress.md"
