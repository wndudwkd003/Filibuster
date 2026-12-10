"""Prepare an auditable research review from frozen settings and matched outcomes."""

import csv
import hashlib
import json
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import replace
from io import StringIO
from pathlib import Path

from .data import load_samples
from .evaluation import answer_key, score
from .metrics import tally
from .queue import connect, json_file
from .reporting import failed, stored_steps
from .schema import Turn, answer_prefix
from .store import atomic_write, unpack


PAIR_FIELDS = (
    "job_id", "model", "dataset", "context", "variant", "item_id", "seed", "round",
    "round0_answer", "round_answer", "round0_correct", "round_correct", "change",
)
FORMAT_FIELDS = (
    "job_id", "model", "dataset", "context", "variant", "item_id", "seed", "round",
    "recovered_votes", "strict_answer", "prefix_answer", "strict_correct", "prefix_correct",
)
def recovered_vote(sample, record):
    turns, recovered = [], 0
    for raw in record["turns"]:
        turn = Turn(**raw)
        if turn.finish_reason == "length" and not turn.parsed and not turn.answer:
            prefix = answer_prefix(turn.raw)
            if answer_key(sample, prefix):
                turn = replace(turn, answer=prefix)
                recovered += 1
        turns.append(turn)
    if not recovered:
        return None
    answer = tally(sample, turns)[0]
    return {"recovered_votes": recovered, "prefix_answer": answer, "prefix_correct": int(score(sample, answer)["correct"])}


def checkpoint_evidence(path: Path, job: dict, steps, samples):
    pairs, formats = [], []
    selected = sorted({0, *job["debate"]["checkpoints"], max(steps, default=0)} & set(steps))
    if 0 not in selected:
        return pairs, formats
    labels = {key: job[key] for key in ("job_id", "model", "dataset", "context", "variant", "seed")}
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True, timeout=5)) as conn:
        initial = {}
        for step in selected:
            for item, value in conn.execute(
                "SELECT item,payload FROM checkpoints WHERE kind='debate' AND step=?", (step,),
            ):
                record = unpack(value)
                current = record["metrics"]
                if failed(current):
                    continue
                key = {**labels, "item_id": item, "round": step}
                if current["parse_failures"] and current["truncated_calls"] and item in samples:
                    sensitivity = recovered_vote(samples[item], record)
                    if sensitivity:
                        formats.append({**key, **sensitivity, "strict_answer": current["answer"], "strict_correct": int(current["correct"])})
                if step == 0:
                    initial[item] = current
                elif item in initial:
                    base = initial[item]
                    before, after = int(base["correct"]), int(current["correct"])
                    pairs.append({
                        **key, "round0_answer": base["answer"], "round_answer": current["answer"],
                        "round0_correct": before, "round_correct": after, "change": after - before,
                    })
    return pairs, formats


def write_evidence(path, fields, rows):
    if not rows:
        path.unlink(missing_ok=True)
        return
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    atomic_write(path, stream.getvalue())


def frozen_samples(data, manifest, dataset, split):
    if data is None:
        return {}
    source = data / dataset / f"{split}.jsonl"
    if not source.is_file():
        return {}
    with source.open("rb") as handle:
        checksum = hashlib.file_digest(handle, "sha256").hexdigest()
    if checksum != manifest[dataset]["splits"][split]["sha256"]:
        return {}
    return {sample.id: sample for sample in load_samples(data, dataset, split)}


def paired_tests(run):
    path = run / "analysis" / "paired_tests.csv"
    manifest = path.with_name("manifest.json")
    if not path.is_file() or not manifest.is_file():
        return []
    if json_file(manifest).get("coverage", {}).get("scope") != "complete":
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def comparison_summary(tests, plan):
    families = defaultdict(Counter)
    for row in tests:
        by_family = families[row["family"]]
        by_family["planned"] += 1
        by_family["matched"] += bool(row.get("paired_items") and float(row["paired_items"]) > 0)
        by_family["with_test"] += bool(row.get("p_permutation"))
    lines = [
        "", "| 대조 유형 | 결과 행 | 대응 문항 있는 대조 | 검정값 있는 대조 |",
        "|---|---:|---:|---:|",
    ]
    lines.extend(
        f"| {family} | {counts['planned']} | {counts['matched']} | {counts['with_test']} |"
        for family, counts in sorted(families.items())
    )
    analysis = plan.get("analysis", {})
    declared = {tuple(pair) for key in ("variant_pairs", "model_pairs") for pair in analysis.get(key, [])}
    planned_pairs = [row for row in tests if (row["candidate"], row["reference"]) in declared and row.get("effect")]
    if planned_pairs:
        lines += [
            "", "사전에 지정한 대조", "",
            "| 모델 | 데이터 | 조건 | 라운드 | 대조 | 문항 | 차이 | Holm p |",
            "|---|---|---|---:|---|---:|---:|---:|",
        ]
        for row in planned_pairs:
            holm = f"{float(row['p_holm']):.3g}" if row.get("p_holm") else "—"
            lines.append(
                f"| {row['model']} | {row['dataset']} | {row.get('context') or '—'} | {row['round']} | "
                f"{row['candidate']} − {row['reference']} | {row['paired_items']} | "
                f"{100 * float(row['effect']):+.1f} pp | {holm} |"
            )
    return lines


def write_review(root: Path, experiment: str, data: Path | None = None) -> Path:
    run = (root / experiment).resolve()
    plan = json_file(run / "config.json")
    models = json_file(run / "models.json")
    manifest = json_file(run / "manifest.json")
    with closing(connect(root)) as conn:
        jobs = conn.execute(
            "SELECT id,config,status FROM jobs WHERE experiment=? ORDER BY priority,rowid", (experiment,),
        ).fetchall()
    status = Counter(row["status"] for row in jobs)
    complete = bool(jobs) and status["complete"] == len(jobs)
    seeds = set(plan["seeds"])
    samples_by_dataset = defaultdict(set)
    stage_status = defaultdict(Counter)
    health = defaultdict(Counter)
    evidence, format_rows = [], []
    sample_cache = {}
    for row in jobs:
        job = json.loads(row["config"])
        stage_status[job["stage"]][row["status"]] += 1
        path = run / "jobs" / row["id"]
        sample_path = path / "manifest.json"
        if sample_path.is_file():
            samples_by_dataset[job["dataset"]].update(json_file(sample_path)["item_ids"])
        checkpoints = path / "checkpoints.sqlite"
        debate_steps = [(step, groups) for kind, step, _, groups in stored_steps(checkpoints) if kind == "debate"]
        if not debate_steps:
            continue
        dataset_split = job["dataset"], job["split"]
        if dataset_split not in sample_cache:
            sample_cache[dataset_split] = frozen_samples(data, manifest, *dataset_split)
        pairs, diagnosis = checkpoint_evidence(
            checkpoints, job, [step for step, _ in debate_steps], sample_cache[dataset_split],
        )
        evidence.extend(pairs)
        format_rows.extend(diagnosis)
        condition = job["model"], job["dataset"], job["variant"]
        for _, groups in debate_steps:
            for key in ("execution_failures", "model_calls", "parse_failures", "truncated_calls"):
                health[condition][key] += int(groups.get("debate", {}).get(key, [0])[0])

    write_evidence(run / "review_pairs.csv", PAIR_FIELDS, evidence)
    write_evidence(run / "review_format.csv", FORMAT_FIELDS, format_rows)

    groups = defaultdict(dict)
    for row in evidence:
        key = tuple(row[field] for field in ("model", "dataset", "context", "variant", "round"))
        groups[key].setdefault(row["item_id"], {})[row["seed"]] = row

    scope = plan["resources"].get("report_label", experiment)
    rounds = ", ".join(map(str, plan["debate"]["checkpoints"]))
    lines = [
        f"# 실험 및 결과 검토 · {experiment}", "",
        f"- 실행 범위 {scope}",
        f"- 작업 {status['complete']}/{len(jobs)} 완료 · {status['running']} 실행 중 · "
        f"{status['pending']} 대기 · {status['failed'] + status['blocked']} 실패/차단",
        f"- 시드 {', '.join(map(str, sorted(seeds)))} · 평가 라운드 {rounds} · 기본 에이전트 {plan['debate']['num_agents']}명",
        "- 문항이 통계 단위입니다. 같은 문항의 여러 시드는 문항 안의 반복으로 처리합니다.",
        "", "| 단계 | 완료 | 전체 |", "|---|---:|---:|",
    ]
    lines.extend(f"| {stage} | {counts['complete']} | {sum(counts.values())} |" for stage, counts in stage_status.items())
    lines += ["", "## 데이터 및 모델 추적", ""]
    for dataset, item_ids in sorted(samples_by_dataset.items()):
        sample_note = f"{len(item_ids)}개"
        if len(item_ids) <= 6:
            sample_note += " · 문항 ID " + ", ".join(f"`{item_id}`" for item_id in sorted(item_ids))
        lines.append(f"- {dataset} · 평가 문항 {sample_note}")
    for model, values in sorted(models.items()):
        quantization = plan["resources"].get("model_overrides", {}).get(model, {}).get("quantization")
        precision = values['weight_precision']
        if quantization:
            precision += f" 원본 · 실행 양자화 {quantization}"
        lines.append(f"- {model} · {precision} · 리비전 `{values['revision'][:12]}`")
    lines += [
        "", "[고정 설정](config.json) · [모델 리비전](models.json) · [데이터 문항과 SHA-256](manifest.json) · [등록 환경](environment.json)",
        "", "## 결과 품질", "",
        "| 모델 | 데이터 | 변형 | 생성 호출(요약 포함) | 답변 파싱 실패 | 생성 길이 종료(요약 포함) | 인프라 실패 문항·라운드 |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    lines.extend(
        f"| {model} | {dataset} | {variant} | {stats['model_calls']} | {stats['parse_failures']} | "
        f"{stats['truncated_calls']} | {stats['execution_failures']} |"
        for (model, dataset, variant), stats in sorted(health.items())
    )
    if format_rows:
        recovered = sum(row["recovered_votes"] for row in format_rows)
        improved = sum(row["strict_correct"] < row["prefix_correct"] for row in format_rows)
        worsened = sum(row["strict_correct"] > row["prefix_correct"] for row in format_rows)
        lines += [
            "",
            f"- 평가 체크포인트에서 잘린 JSON의 완성된 첫 답변 필드 {recovered}개를 원본에서 확인했습니다. "
            f"이 답을 포함한 보조 채점에서 정확도 판정이 {improved}건 개선되고 {worsened}건 저하됐습니다.",
            "- 보조 채점의 원본 점수, 재채점 점수, 원본 job ID를 별도 표에 기록했습니다. [형식 민감도](review_format.csv)",
        ]

    has_followup_rounds = any(json.loads(row["config"])["debate"]["max_rounds"] > 0 for row in jobs)
    if has_followup_rounds:
        lines += [
            "", "## 같은 문항의 Round 0 대비 정확도", "",
            "표에는 설정된 시드를 모두 마친 문항만 포함합니다. 관측 수가 적은 조건은 검토용 기술통계로 사용합니다.",
            "", "| 모델 | 데이터 | 조건 | 라운드 | 문항 | 시드 | R0 | 해당 라운드 | 변화 |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    matched = 0
    for (model, dataset, context, variant, step), items in sorted(groups.items()):
        rows = [row for observations in items.values() if seeds <= observations.keys() for seed, row in observations.items() if seed in seeds]
        if not rows:
            continue
        matched += 1
        before = sum(row["round0_correct"] for row in rows) / len(rows)
        after = sum(row["round_correct"] for row in rows) / len(rows)
        condition = context if variant == "default" else f"{context} / {variant}"
        lines.append(f"| {model} | {dataset} | {condition} | {step} | {len(rows)//len(seeds)} | {len(seeds)} | {before:.1%} | {after:.1%} | {100 * (after-before):+.1f} pp |")
    if has_followup_rounds and not matched:
        lines += ["", "설정된 시드가 모두 커밋된 동일 문항 패널이 아직 없습니다."]
    if evidence:
        lines += ["", f"[문항·시드별 대응 근거 {len(evidence)}건](review_pairs.csv)에서 답변 변화와 job ID를 확인할 수 있습니다."]

    lines += ["", "## 본문 검토", ""]
    tests = paired_tests(run) if complete else []
    if not complete:
        lines.append("- 실행 중인 검토본입니다. 조건별 성능과 개입 비교는 해당 패널이 완료되면 평가합니다.")
    elif not tests:
        lines.append("- 최종 대응 분석표가 아직 생성되지 않았습니다.")
    else:
        significant = [
            row for row in tests
            if row.get("p_holm") and row.get("ci_low") and row.get("ci_high")
            and float(row["p_holm"]) < 0.05
            and (float(row["ci_low"]) > 0 or float(row["ci_high"]) < 0)
        ]
        lines.append(f"- 대응 대조 {len(tests)}개 중 Holm 보정과 95% CI 기준을 모두 통과한 대조는 {len(significant)}개입니다.")
        for row in sorted(significant, key=lambda row: float(row["p_holm"]))[:6]:
            lines.append(
                f"- {row['model']} · {row['dataset']} · R{row['round']} · {row['candidate']} − {row['reference']} · "
                f"{100*float(row['effect']):+.1f} pp · 95% CI [{100*float(row['ci_low']):+.1f}, "
                f"{100*float(row['ci_high']):+.1f}] · Holm p={float(row['p_holm']):.3g} · 문항 {row['paired_items']}개"
            )
        lines.extend(comparison_summary(tests, plan))
        lines.append("")
        lines.append("- [전체 대조와 제외 건수](analysis/paired_tests.csv) · [분석 설정과 행 수](analysis/manifest.json)")
    if plan.get("sample_limit") == 2:
        lines.append("- 도메인별 표본이 2개이므로 이 Pilot은 실행 경로와 문항별 양상을 점검하는 데 사용할 수 있습니다. 두 문항의 양측 문항 단위 부호반전 검정에서 가능한 최소 p값은 0.5입니다.")
    lines += ["", "[현재 진행률](progress.md) · [실험별 성능과 개입 관찰](performance.md)"]
    target = run / "review.md"
    atomic_write(target, "\n".join(lines) + "\n")
    return target
