"""Summarize exploratory evidence from an unchanged, completed pilot analysis."""

import json
from pathlib import Path

import pandas as pd

from .store import atomic_write, write_json


KEYS = ["dataset", "split", "model", "context", "variant", "item_id", "seed"]
TABLES = ("rounds", "paired_tests", "information_transitions", "context_activations", "probes", "interventions")


def read_table(directory: Path, name: str) -> pd.DataFrame:
    path = directory / f"{name}.csv"
    if not path.is_file() or not path.stat().st_size:
        return pd.DataFrame()
    return pd.read_csv(path, dtype={"item_id": "string", "seed": "string"}, low_memory=False)


def number(value):
    return None if pd.isna(value) else float(value)


def select(table: pd.DataFrame, **fields) -> pd.DataFrame:
    if table.empty or not set(fields).issubset(table):
        return table.iloc[0:0]
    for key, value in fields.items():
        table = table[table[key].eq(value)]
    return table


def cohort(table: pd.DataFrame, fields) -> pd.DataFrame:
    """Require a unique observation for each intended pair or trajectory slot."""
    if not set(fields).issubset(table):
        return table.iloc[0:0]
    return table.drop_duplicates(fields, keep=False)


def items(table: pd.DataFrame) -> int:
    return int(table["item_id"].nunique()) if "item_id" in table else 0


def field_sum(table: pd.DataFrame, field: str):
    return number(pd.to_numeric(table[field], errors="coerce").sum(min_count=1)) if field in table else None


def share(table: pd.DataFrame, field: str, denominator: str):
    total, count = field_sum(table, field), field_sum(table, denominator)
    return total / count if count and total is not None else None


def item_mean(table: pd.DataFrame, value: str):
    if table.empty or value not in table:
        return None
    return number(table.groupby(["split", "item_id"])[value].mean().mean())


def trajectory_pairs(rounds: pd.DataFrame, final_round: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not {*KEYS, "round", "executed_correct", "parsed_answers", "valid_answers", "n_agents"}.issubset(rounds):
        return pd.DataFrame(), pd.DataFrame()
    rows = rounds[KEYS + ["round", "executed_correct", "parsed_answers", "valid_answers", "n_agents"]].copy()
    rows["clean"] = rows["parsed_answers"].eq(rows["n_agents"]) & rows["valid_answers"].eq(rows["n_agents"])
    rows = cohort(rows.dropna(subset=["executed_correct"]), KEYS + ["round"])
    if not final_round:
        return pd.DataFrame(), rows
    pair = rows[rows["round"].eq(0)].merge(
        rows[rows["round"].eq(final_round)], on=KEYS, suffixes=("_start", "_end"), validate="one_to_one",
    )
    pair["change"] = pair["executed_correct_end"] - pair["executed_correct_start"]
    return pair, rows


def transition_stats(pair: pd.DataFrame) -> dict:
    result = {"matched_round_items": items(pair), "matched_trajectories": len(pair)}
    if pair.empty:
        return {**result, "format_clean_matched_items": 0, "gain": None, "strict_gain": None,
                "wrong_start_recovery": None, "right_start_retention": None}
    clean = pair[pair["clean_start"] & pair["clean_end"]]
    return {
        **result,
        "format_clean_matched_items": items(clean),
        "gain": item_mean(pair, "change"),
        "strict_gain": item_mean(clean, "change"),
        "wrong_start_recovery": item_mean(pair[pair["executed_correct_start"].eq(0)], "executed_correct_end"),
        "right_start_retention": item_mean(pair[pair["executed_correct_start"].eq(1)], "executed_correct_end"),
    }


def paired_families(tests: pd.DataFrame) -> tuple[list, list]:
    fields = {"dataset", "family", "paired_items", "p_holm", "ci_low", "ci_high", "effect"}
    if not fields.issubset(tests):
        return [], []
    finite = tests.dropna(subset=["p_holm", "ci_low", "ci_high", "effect"])
    signals = finite[finite["p_holm"].lt(.05) & (finite["ci_low"].gt(0) | finite["ci_high"].lt(0))]
    summaries = []
    for (dataset, family), group in tests.groupby(["dataset", "family"]):
        matched = group[group["paired_items"].gt(0)]
        summaries.append({
            "dataset": dataset, "family": family, "contrasts": len(group), "matched_contrasts": len(matched),
            "testable_contrasts": int(group["p_holm"].notna().sum()),
            "supported_contrasts": len(select(signals, dataset=dataset, family=family)),
            "median_paired_items": number(matched["paired_items"].median()) if len(matched) else None,
        })
    columns = ["dataset", "family", "split", "model", "context", "variant", "round", "candidate", "reference",
               "paired_items", "effect", "ci_low", "ci_high", "p_holm"]
    signals = signals.dropna(subset=["paired_items"]).sort_values(["p_holm", "dataset", "family"])
    return summaries, signals[[column for column in columns if column in signals]].to_dict("records")


def lagged_recovery(rows, information, final_round):
    fields = KEYS + ["round"]
    if not final_round or rows.empty or not {*fields, "verified_relevant_gain"}.issubset(information):
        return [], "다음 라운드 오답 복구 분석에는 온라인 궤적과 라운드별 검증 근거 획득 기록이 필요합니다."
    gain = cohort(information, fields)[fields + ["verified_relevant_gain"]].dropna()
    wrong = rows[rows["executed_correct"].eq(0) & rows["clean"] & rows["round"].lt(final_round)][fields]
    wrong = wrong.merge(gain, on=fields, validate="one_to_one")
    later = rows[rows["round"].gt(0) & rows["clean"]][fields + ["executed_correct"]].copy()
    later["round"] -= 1
    pairs = wrong.merge(later, on=fields, validate="one_to_one")
    if pairs.empty:
        return [], "오답과 근거 획득이 기록된 시점에 이어 형식이 유효한 다음 라운드를 확인한 문항이 없습니다."
    pairs["period"] = pairs["round"].ge(final_round // 2).map({True: "late", False: "early"})
    pairs["gained"] = pairs["verified_relevant_gain"].gt(0)
    result = []
    group_fields = ["dataset", "split", "model", "context", "period"]
    for keys, group in pairs.groupby(group_fields):
        exposed, control = group[group["gained"]], group[~group["gained"]]
        recovered_exposed = item_mean(exposed, "executed_correct")
        recovered_control = item_mean(control, "executed_correct")
        per_item = exposed.groupby("item_id")["executed_correct"].mean().rename("gain").to_frame().join(
            control.groupby("item_id")["executed_correct"].mean().rename("no_gain"), how="inner",
        )
        adequate = min(items(exposed), items(control)) >= 2
        difference = recovered_exposed - recovered_control if adequate else None
        result.append({
            **dict(zip(group_fields, keys)), "gain_items": items(exposed), "no_gain_items": items(control),
            "items_in_both": len(per_item), "gain_transitions": len(exposed), "no_gain_transitions": len(control),
            "next_round_recovery_gain": recovered_exposed, "next_round_recovery_no_gain": recovered_control,
            "descriptive_difference": difference,
            "same_item_difference": number((per_item["gain"] - per_item["no_gain"]).mean()) if len(per_item) >= 2 else None,
        })
    diagnostic = ""
    if not any(row["descriptive_difference"] is not None for row in result):
        diagnostic = "동일 모델·정책·시간 구간에서 근거 획득 문항과 미획득 문항이 각각 두 개 이상인 경우가 없었습니다."
    return result, diagnostic


def dataset_stats(rounds, pair, information, activation, probes, interventions):
    bounded = activation if "context" not in activation else activation[activation["context"].ne("full_history")].copy()
    if "first_active_round" in bounded:
        bounded["active"] = bounded["first_active_round"].notna()
    activated = bounded[bounded["active"]] if "active" in bounded else bounded.iloc[0:0]
    verified = information[information["verified_relevant_gain"].gt(0)] if "verified_relevant_gain" in information else information.iloc[0:0]
    targets = probes[probes["target_count"].gt(0)] if "target_count" in probes else probes.iloc[0:0]
    valid_targets = select(targets, probe_scored=True)
    replay = select(interventions, action="practical_replay")
    restored = replay[replay["restored_claims"].gt(0)] if "restored_claims" in replay else replay.iloc[0:0]
    return {
        "items": items(rounds), "models": int(rounds["model"].nunique()),
        "parsed_answer_rate": share(rounds, "parsed_answers", "n_agents"),
        "valid_answer_rate": share(rounds, "valid_answers", "n_agents"),
        "length_call_rate": share(rounds, "truncated_calls", "model_calls"),
        **transition_stats(pair),
        "active_context_items": items(activated), "min_policy_items_measured": items(bounded),
        "activation_rate": item_mean(bounded, "active"),
        "verified_gain_items": items(verified), "information_items": items(information),
        "probe_target_items": items(targets), "valid_probe_target_items": items(valid_targets),
        "probe_rows": len(probes), "valid_probe_rows": len(select(probes, probe_scored=True)),
        "restored_replay_items": items(restored), "replay_items": items(replay),
    }


def fmt(value):
    return "—" if value is None else f"{value:.1%}"


def pp(value):
    return "—" if value is None else f"{100 * value:+.1f} pp"


def markdown(report: dict) -> str:
    lines = [
        "# 예비 실험 분석 근거", "",
        "문항을 분석 단위로 삼았습니다. 같은 문항에서 나온 시드와 조건의 기술통계는 문항 내에서 평균했습니다.",
        "대응 검정은 기존 분석의 사후 Holm 보정값을 사용합니다. 예비 패널에서는 독립적인 재현이 아직 남아 있습니다.",
        "", "## 데이터셋별 완료 범위 및 결과", "",
        "| 데이터 | 문항 | R0·종료 대응 | 형식 충족 대응 | JSON 파싱 | 출력 한도 도달 | 종료 정확도 변화 | 형식 충족 변화 | 초기 오답 복구 | 초기 정답 유지 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in report["datasets"].items():
        values = (name, row["items"], row["matched_round_items"], row["format_clean_matched_items"],
                  fmt(row["parsed_answer_rate"]), fmt(row["length_call_rate"]), pp(row["gain"]), pp(row["strict_gain"]),
                  fmt(row["wrong_start_recovery"]), fmt(row["right_start_retention"]))
        lines.append("| " + " | ".join(map(str, values)) + " |")
    lines += [
        "", "## 조작 및 정보 지표의 관측 범위", "",
        "| 데이터 | 제한 정책 적용 문항 | 관련 근거 획득 | 평가 가능한 회상 대상 | 누락 근거가 재주입된 문항 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, row in report["datasets"].items():
        lines.append(
            f"| {name} | {row['active_context_items']}/{row['min_policy_items_measured']} | "
            f"{row['verified_gain_items']}/{row['information_items']} | {row['valid_probe_target_items']}/{row['probe_target_items']} | "
            f"{row['restored_replay_items']}/{row['replay_items']} |",
        )
    if report["paired_families"]:
        lines += ["", "## 대응 비교", "", "| 데이터 | 비교군 | 전체 | 대응 가능 | 검정 가능 | Holm 및 CI 기준 충족 |",
                  "|---|---|---:|---:|---:|---:|"]
        for row in report["paired_families"]:
            lines.append(
                f"| {row['dataset']} | {row['family']} | {row['contrasts']} | {row['matched_contrasts']} | "
                f"{row['testable_contrasts']} | {row['supported_contrasts']} |",
            )
    if report["paired_signals"]:
        lines += ["", "## 독립 재현을 검토할 관측치", ""]
        for row in report["paired_signals"]:
            lines.append(f"- {row.get('model', '—')} · {row['dataset']} · {row.get('candidate', '—')} / {row.get('reference', '—')} · "
                         f"R{row.get('round', '—')} · 차이 {pp(row['effect'])}, 95% CI [{pp(row['ci_low'])}, {pp(row['ci_high'])}] · "
                         f"문항 {row['paired_items']}, Holm p {row['p_holm']:.3g}")
    lag = [row for row in report["lagged_recovery"] if row["descriptive_difference"] is not None]
    if lag:
        lines += ["", "## 검증된 근거 획득 뒤 다음 라운드 오답 복구", "",
                  "오답이었던 시점에서 관련 근거를 새로 획득한 경우와 같은 지표가 0인 경우를 비교합니다. "
                  "두 집단에 같은 문항이 들어갈 수 있습니다. 획득 여부는 관측값이며 인과효과는 이 표에서 식별되지 않습니다.", "",
                  "| 데이터 | 모델 | 정책 | 구간 | 획득 후 복구 | 미획득 후 복구 | 획득 / 미획득 문항 | 동일 문항 차이 |",
                  "|---|---|---|---|---:|---:|---:|---:|"]
        for row in lag:
            lines.append(f"| {row['dataset']} | {row['model']} | {row['context']} | {row['period']} | "
                         f"{fmt(row['next_round_recovery_gain'])} | {fmt(row['next_round_recovery_no_gain'])} | "
                         f"{row['gain_items']} / {row['no_gain_items']} | {pp(row['same_item_difference'])} ({row['items_in_both']}) |")
    if report["diagnostics"]:
        lines += ["", "## 진단", "", *(f"- {line}" for line in report["diagnostics"])]
    detail = "[구조화 분석](followup_evidence.json)"
    if report["paired_families"]:
        detail = "[대응 검정 원본](paired_tests.csv) · " + detail
    lines += ["", detail]
    return "\n".join(lines) + "\n"


def summarize_evidence(run: Path) -> dict:
    directory = Path(run) / "analysis"
    path = directory / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    coverage = manifest.get("coverage", {"scope": "unregistered"})
    report = {
        "coverage": coverage, "ready": coverage.get("scope") == "complete", "final_round": None,
        "datasets": {}, "design_cells": [], "paired_families": [], "paired_signals": [], "lagged_recovery": [], "diagnostics": [],
        "paths": {"markdown": "analysis/followup_evidence.md", "json": "analysis/followup_evidence.json"},
    }
    if not report["ready"]:
        report["diagnostics"].append("분석 매니페스트에서 전체 작업 완료를 확인하지 못했습니다.")
        return report
    tables = {name: read_table(directory, name) for name in TABLES}
    trials = select(tables["rounds"], mode="debate", variant="default")
    if trials.empty:
        report["ready"] = False
        report["diagnostics"].append("기본 프로토콜의 온라인 토론 궤적을 확인하지 못했습니다.")
        return report
    config = json.loads((directory.parent / "config.json").read_text(encoding="utf-8"))
    final_round = int(config["debate"]["max_rounds"])
    report["final_round"] = final_round
    information = select(tables["information_transitions"], scope="group", mode="debate", variant="default")
    activation = select(tables["context_activations"], mode="debate", variant="default")
    probes = select(tables["probes"], mode="debate", variant="default")
    interventions = select(tables["interventions"], variant="default")
    pair, rows = trajectory_pairs(trials, final_round)
    report["paired_families"], report["paired_signals"] = paired_families(tables["paired_tests"])
    report["lagged_recovery"], lag_error = lagged_recovery(rows, information, final_round)
    if lag_error:
        report["diagnostics"].append(lag_error)
    for name, table in trials.groupby("dataset", sort=True):
        subsets = [select(source, dataset=name) for source in (pair, information, activation, probes, interventions)]
        report["datasets"][name] = dataset_stats(table, *subsets)
    dimensions = ["dataset", "split", "model", "context"]
    for keys, table in trials.groupby(dimensions, sort=True):
        design = dict(zip(dimensions, keys))
        subsets = [select(source, **design) for source in (pair, information, activation, probes, interventions)]
        report["design_cells"].append({**design, **dataset_stats(table, *subsets)})
    if not probes.empty and "probe_scored" not in probes:
        report["diagnostics"].append("기존 회상 파일에 출력 형식 검증 여부가 기록되어 있지 않습니다.")
    if not report["paired_families"]:
        report["diagnostics"].append("완료된 실행에서 사용 가능한 대응 검정을 확인하지 못했습니다.")
    write_json(directory / "followup_evidence.json", report)
    atomic_write(directory / "followup_evidence.md", markdown(report))
    return report
