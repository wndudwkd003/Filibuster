"""Freeze a held-out confirmation design after the completed R16 review."""

import csv
import json
from collections import defaultdict
from math import isfinite
from pathlib import Path

from .config import ALL_DATASETS, ALL_MODELS, merge, planned_jobs, read_plan
from .generation_quality import calibrated_settings
from .queue import json_file, prepared_manifest
from .store import atomic_write, write_json


MAIN_EXPERIMENT = "filibuster_confirmatory_4090"
CALIBRATION_EXPERIMENT = "filibuster_confirmatory_format_4090"
SEEDS = [42, 43, 44]
MEMORY_DATASETS = ["proofwriter", "hiddenbench"]


def rows(path):
    if path.is_file() and path.stat().st_size > 1:
        with path.open(encoding="utf-8", newline="") as handle:
            yield from csv.DictReader(handle)


def number(row, key, default=0):
    value = row.get(key)
    parsed = float(value) if value not in (None, "") else default
    return parsed if isfinite(parsed) else default


def yes(value):
    return value in ("True", "true", "1", "1.0")


def failure_free(row):
    return not (yes(row.get("execution_failed")) or any(
        number(row, key) for key in ("overflow_calls", "generation_error_calls", "parse_failures")
    ))


def enough_pairs(row):
    paired = number(row, "paired_items")
    largest = max(number(row, "candidate_items"), number(row, "reference_items"))
    return paired >= 12 and paired >= .8 * largest


def activation_rates(analysis):
    activation = defaultdict(dict)
    for row in rows(analysis / "context_activations.csv"):
        if row["mode"] != "debate" or row["variant"] != "default":
            continue
        key = row["dataset"], row["model"], row["context"]
        unit = row["item_id"], row["seed"]
        active = bool(row["first_active_round"]) and number(row, "first_active_round") <= 16
        activation[key][unit] = activation[key].get(unit, False) or active
    return {key: sum(units.values()) / len(units) for key, units in activation.items() if units}


def choose_memory(contrasts, activation):
    choice = {}
    for dataset in MEMORY_DATASETS:
        direction = defaultdict(list)
        for row in contrasts:
            if row["dataset"] != dataset or row["family"] != "context" or number(row, "round") != 16:
                continue
            policy = row["candidate"]
            if (policy in ("sliding_window", "recursive_summary") and row["reference"] == "full_history"
                    and activation.get((dataset, row["model"], policy), 0) >= .5
                    and enough_pairs(row) and row.get("effect")):
                direction[policy].append(number(row, "effect"))
        candidates = {
            name: abs(sum(effects) / len(effects)) for name, effects in direction.items()
            if max(sum(effect > 0 for effect in effects), sum(effect < 0 for effect in effects)) >= 2
        }
        strongest = max(candidates, key=candidates.get) if candidates else "sliding_window"
        choice[dataset] = strongest if candidates.get(strongest, 0) >= .05 else "sliding_window"
    return choice


def persistent_hiddenbench(analysis):
    wrong = {8: set(), 16: set()}
    for row in rows(analysis / "rounds.csv"):
        if row["dataset"] != "hiddenbench" or row["context"] != "full_history" or row["variant"] != "default":
            continue
        step = int(number(row, "round"))
        if step in wrong and failure_free(row) and yes(row.get("wrong_consensus")):
            wrong[step].add((row["model"], row["item_id"], row["seed"]))
    persistent = wrong[8] & wrong[16]
    return {"items": len({item for _, item, _ in persistent}), "models": len({model for model, _, _ in persistent})}


def joint_panels(data):
    panels = {}
    for dataset in ALL_DATASETS:
        folder = data / dataset
        with (folder / "pilot.jsonl").open(encoding="utf-8") as handle:
            pilot = {json.loads(line)["id"] for line in handle}
        with (folder / "main.jsonl").open(encoding="utf-8") as handle:
            main = {json.loads(line)["id"] for line in handle}
        if not main or pilot & main:
            raise SystemExit(f"The frozen {dataset} panel overlaps pilot or is empty.")
        panels[dataset] = len(main)
    return panels


def confirmation_plans(pilot, memory, disclosure):
    generation = {**pilot["generation"], "max_new_tokens": 512}
    base = {
        "split": "main", "models": ALL_MODELS, "datasets": ALL_DATASETS, "seeds": SEEDS,
        "contexts": ["full_history"], "generation": generation,
        "context_settings": pilot["context_settings"],
        "resources": merge(pilot["resources"], {
            "backend": "transformers", "available_gpus": [2, 3], "report_label": "RTX 4090 · 분리 main 패널 본실험",
        }),
        "interventions": {"actions": [], "rounds": []},
    }
    plan = merge(base, {
        "experiment": MAIN_EXPERIMENT,
        "debate": {"num_agents": 3, "max_rounds": 32, "checkpoints": [0, 1, 2, 4, 8, 16, 32]},
        "information": {"datasets": MEMORY_DATASETS, "probe_rounds": [8, 16, 32], "probe_max_tokens": 512},
        "analysis": {"primary_rounds": [4, 8, 16, 32], "standard_mad_variant": "standard_mad_4", "standard_mad_round": 4},
        "stages": [
            *({"name": f"{dataset}_memory", "datasets": [dataset], "contexts": ["full_history", policy], "priority": 10}
              for dataset, policy in memory.items()),
            {"name": "other_domains", "datasets": [name for name in ALL_DATASETS if name not in MEMORY_DATASETS], "priority": 20},
            {"name": "standard_mad", "variant": "standard_mad_4", "priority": 10, "protocol": "standard",
             "debate": {"max_rounds": 4, "checkpoints": [0, 1, 2, 4]}, "information": {"datasets": []}},
            {"name": "compute_matched_baselines", "mode": "baselines", "datasets": MEMORY_DATASETS, "priority": 30},
        ],
    })
    if disclosure:
        variants = [("disclosure_early", 4), ("disclosure_late", 8), ("disclosure_sham", None)]
        plan["stages"][:0] = [
            {"name": variant, "variant": variant, "datasets": ["hiddenbench"], "priority": 0,
             "debate": {"max_rounds": 16, "checkpoints": [0, 1, 2, 4, 8, 16]}, "information": {"datasets": []},
             "disclosure": {"first_round": 4, "release_round": release}}
            for variant, release in variants
        ]
        plan["analysis"]["variant_pairs"] = [["disclosure_early", "disclosure_late"], ["disclosure_late", "disclosure_sham"]]
    calibration = merge(base, {
        "experiment": CALIBRATION_EXPERIMENT, "sample_limit": 2, "seeds": [42],
        "debate": {"num_agents": 3, "max_rounds": 0, "checkpoints": [0]}, "information": {"datasets": []},
        "analysis": {"primary_rounds": [0]},
        "stages": [{"name": f"cap_{cap}", "variant": f"cap_{cap}", "generation": {"max_new_tokens": cap}}
                   for cap in (512, 1024, 2048)],
    })
    return plan, calibration


def review_and_plan(run: Path, data: Path):
    from .followup_evidence import summarize_evidence

    analysis = run / "analysis"
    manifest = json_file(analysis / "manifest.json")
    if manifest.get("status") != "ready" or manifest["coverage"]["scope"] != "complete":
        raise SystemExit("The R16 review requires complete execution and analysis.")
    pilot = json_file(run / "config.json")
    evidence = summarize_evidence(run)
    contrasts = list(rows(analysis / "paired_tests.csv"))
    activation = activation_rates(analysis)
    memory = choose_memory(contrasts, activation)
    hidden = persistent_hiddenbench(analysis)
    disclosure = hidden["items"] >= 8 and hidden["models"] >= 2
    panels = joint_panels(data)
    plan, calibration = confirmation_plans(pilot, memory, disclosure)
    output = run / "followup"
    plan_path, calibration_path = output / "confirmatory_plan.yaml", output / "main_format_plan.yaml"
    report_path = output / "decision.md"
    qualified = [
        row for row in contrasts if row["family"] in ("round_gain", "baseline", "standard_mad", "context", "intervention")
        and number(row, "round") == 16 and enough_pairs(row) and abs(number(row, "effect")) >= .05
        and number(row, "p_holm", 1) < .05 and number(row, "ci_low") * number(row, "ci_high") > 0
    ]
    tables = [
        "# R16 완료 검토와 본실험 결정", "",
        "[정량 검토](../analysis/followup_evidence.md) · [코드 검토 보고서](../review.md) · [대응 검정](../analysis/paired_tests.csv)",
        "", "## 논문 기여 후보", "",
        "실질 차이 5%p, 대응 문항 12개 이상, 두 조건 중 큰 평가 집합의 80% 이상 대응, Holm 보정 p<0.05, 신뢰구간 방향을 만족하는 R16 탐색 결과를 기록한다. 여러 시드의 재현, 형식·실행 민감도 및 독립 문항의 확인이 남는다.", "",
    ]
    if qualified:
        tables += ["| 모델 | 데이터 | 비교 | 대응 문항 | 차이 | Holm p |", "|---|---|---|---:|---:|---:|"]
        tables += [
            f"| {r['model']} | {r['dataset']} | {r['candidate']} / {r['reference']} | {int(number(r, 'paired_items'))} "
            f"| {number(r, 'effect'):+.1%} | {number(r, 'p_holm'):.3g} |"
            for r in sorted(qualified, key=lambda row: number(row, "p_holm"))
        ]
    else:
        tables.append("현재 선별 기준을 충족한 R16 기여 후보가 없다. 본실험에서 효과 크기와 불확실성을 추정한다.")
    tables += ["", "## 부족한 실험과 새 인과 비교", ""]
    for dataset, panel in sorted(evidence["datasets"].items()):
        tables.append(
            f"- {dataset}에서 실제 기억 처리 {panel.get('active_context_items', 0)}문항, 검증 근거 증가 "
            f"{panel.get('verified_gain_items', 0)}문항, 평가 가능한 회상 대상 {panel.get('probe_target_items', 0)}문항을 관찰했다."
        )
    tables += ["", f"HiddenBench에서 R8과 R16에 오답 합의가 지속된 문항은 {hidden['items']}개이며 {hidden['models']}개 백본에서 관찰했다."]
    if disclosure:
        tables.append("실제 분산 근거의 R4 공개, R8 공개, 같은 길이 대조를 비교한다. 초기 근거 배정, 시드, 입력과 출력 한도를 맞추고 공개 정책이 이후 오답 합의와 복구에 미치는 영향을 추정한다. 일찍 공개하면 근거에 노출되는 라운드 수도 늘어난다.")
    else:
        tables.append("반복된 장기 오답 합의 사례가 적어 공개 시점 조작을 본실험의 주 분석으로 등록하지 않았다. 전 라운드의 정답 유지·복구와 실제 기억 처리 시점 적용 여부를 먼저 검증한다.")
    tables += ["", "## 독립 본실험", ""]
    tables += [f"- {name} main 전체 {count}문항" for name, count in panels.items()]
    tables += ["", f"- 모델 네 종과 시드 {', '.join(map(str, SEEDS))} 사용", "- R32 궤적과 동일 문항의 R4 표준 토론을 비교",
               *[f"- {dataset}의 전체 기록과 {policy} 비교" for dataset, policy in memory.items()],
               "- 본실험 결과를 열기 전에 실험 조건을 고정한다. main 생성 검증은 JSON 형식·유효 답변·출력 종료만으로 판단한다.",
               "", "[본실험 계획](confirmatory_plan.yaml) · [생성 형식 검증 계획](main_format_plan.yaml) · [생성 검증 후 범위](calibration_scope.json)"]
    write_json(plan_path, plan)
    write_json(calibration_path, calibration)
    prepared_manifest(data, planned_jobs(read_plan(plan_path)))
    prepared_manifest(data, planned_jobs(read_plan(calibration_path)))
    atomic_write(report_path, "\n".join(tables) + "\n")
    return {"plan_path": plan_path, "calibration_plan_path": calibration_path, "report_path": report_path}


def qualify_plan(plan_path: Path, profile_path: Path, data: Path):
    plan = read_plan(plan_path)
    passing = json_file(profile_path)["profiles"]
    stages = []
    excluded = set()
    for stage in plan["stages"]:
        models, datasets = stage.get("models", plan["models"]), stage.get("datasets", plan["datasets"])
        groups = defaultdict(list)
        for dataset in datasets:
            eligible = tuple(model for model in models if dataset in passing.get(model, {}))
            excluded.update((model, dataset) for model in models if model not in eligible)
            if eligible:
                groups[eligible].append(dataset)
        for index, (eligible, datasets) in enumerate(groups.items()):
            name = stage["name"] if len(groups) == 1 else f"{stage['name']}_{index + 1}"
            stages.append({**stage, "name": name, "models": list(eligible), "datasets": datasets})
    write_json(plan_path.parent / "calibration_scope.json", {"excluded_model_dataset_pairs": sorted(excluded)})
    if not stages:
        return None
    plan["stages"] = stages
    calibrated_settings(plan, [profile_path], data)
    path = plan_path.parent / "qualified_confirmatory_plan.yaml"
    write_json(path, plan)
    return path
