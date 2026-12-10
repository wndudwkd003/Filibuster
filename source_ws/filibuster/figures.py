"""Generate reproducible scientific figures from the exported analysis tables."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


COLORS = ["#225ea8", "#df6515", "#19847a", "#7c477c", "#765e28", "#64748b"]
MARKERS = ["o", "s", "^", "D", "P", "v", "x"]


def save(figure, directory: Path, name: str) -> None:
    figure.savefig(directory / f"{name}.pdf", bbox_inches="tight")
    figure.savefig(directory / f"{name}.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


def clean(axis, xlabel: str, ylabel: str) -> None:
    axis.set(xlabel=xlabel, ylabel=ylabel)
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", alpha=0.25)
    axis.set_axisbelow(True)


def title(value: str) -> str:
    return value.replace("_", " ")


def draw_lines(axis, table, series: str, x: str, y: str, xlabel: str, ylabel: str) -> None:
    for index, (label, part) in enumerate(table.groupby(series)):
        part = part.sort_values(x)
        axis.plot(
            part[x], part[y], label=title(str(label)),
            color=COLORS[index % len(COLORS)], marker=MARKERS[index % len(MARKERS)],
            linewidth=1.7, markersize=3.2, markevery=max(1, len(part) // 10),
        )
    clean(axis, xlabel, ylabel)
    if table[series].nunique() > 1:
        axis.legend(frameon=False, fontsize=8)


def series_figure(
    directory: Path,
    name: str,
    table: pd.DataFrame,
    series: str,
    ylabel: str,
    metric: str,
    x: str = "round",
    xlabel: str = "Debate round",
    facet: str | None = None,
) -> None:
    if table.empty or metric not in table or table[metric].notna().sum() == 0:
        return
    pieces = list(table.groupby(facet)) if facet else [("", table)]
    ncols = min(3, len(pieces))
    nrows = (len(pieces) + ncols - 1) // ncols
    figure, axes = plt.subplots(nrows, ncols, figsize=(5.3 * ncols, 3.7 * nrows), squeeze=False)
    row_axes = axes.ravel()
    for axis, (label, part) in zip(row_axes, pieces):
        grouped = part.groupby([series, x], as_index=False)[metric].mean()
        draw_lines(axis, grouped, series, x, metric, xlabel, ylabel)
        if label:
            axis.set_title(title(str(label)))
        if x == "tokens":
            axis.set_xscale("log")
        if metric == "utility":
            axis.axhline(0, color="#4b5563", linewidth=0.8, linestyle=":")
    for axis in row_axes[len(pieces):]:
        axis.remove()
    figure.tight_layout()
    save(figure, directory, name)


def information_figure(directory: Path, table: pd.DataFrame) -> None:
    if table.empty or "retention" not in table:
        return
    summaries = table.groupby(["context", "round"], as_index=False)[
        ["known_valid", "present_valid", "gain", "loss", "recovered"]
    ].mean()
    figure, axes = plt.subplots(1, 3, figsize=(15, 3.7))
    draw_lines(axes[0], summaries, "context", "round", "known_valid", "Debate round", "Acquired verified claims")
    draw_lines(axes[1], summaries, "context", "round", "present_valid", "Debate round", "Claims present in group inputs")
    draw_lines(axes[2], summaries, "context", "round", "gain", "Debate round", "New verified claims")
    figure.tight_layout()
    save(figure, directory, "04-information-acquisition-retention")


def error_figure(directory: Path, table: pd.DataFrame) -> None:
    transitions = [
        ("correct_to_wrong_rate", "Loss among previous correct decisions"),
        ("wrong_to_correct_rate", "Recovery among previous errors"),
        ("wrong_consensus_rate", "Unanimous incorrect decisions"),
    ]
    if table.empty or not set(metric for metric, _ in transitions).issubset(table):
        return
    figure, axes = plt.subplots(1, 3, figsize=(15, 3.7))
    for axis, (metric, label) in zip(axes, transitions):
        group = table.groupby(["context", "round"], as_index=False)[metric].mean()
        draw_lines(axis, group, "context", "round", metric, "Debate round", label)
    figure.tight_layout()
    save(figure, directory, "05-error-persistence-recovery")


def utility_figure(directory: Path, effects: pd.DataFrame) -> None:
    if effects.empty:
        return
    effects = effects[effects["family"].isin(["utility", "pre_post"]) & effects["effect"].notna()]
    if effects.empty:
        return
    groups = list(effects.groupby("context"))
    figure, axes = plt.subplots(2, len(groups), figsize=(5 * len(groups), 6.5), squeeze=False)
    for index, (label, part) in enumerate(groups):
        for axis, family, ylabel in zip(
            axes[:, index], ["pre_post", "utility"], ["Accuracy change from checkpoint", "Accuracy gain vs continuation"],
        ):
            values = part[part["family"].eq(family)].groupby(["candidate", "round"], as_index=False)["effect"].mean()
            draw_lines(axis, values, "candidate", "round", "effect", "Checkpoint round", ylabel)
            axis.axhline(0, color="#4b5563", linewidth=0.8, linestyle=":")
        axes[0, index].set_title(title(label))
    figure.tight_layout()
    save(figure, directory, "06-intervention-utility-crossover")


def save_effect_heatmap(directory, name, data, probability, heading, metric) -> None:
    limit = max(1, float(np.nanmax(np.abs(data))))
    figure, axis = plt.subplots(figsize=(max(5, 1.3 * len(data.columns) + 2.5), max(3, len(data) * 0.45 + 1)))
    image = axis.imshow(np.ma.masked_invalid(data.to_numpy()), cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto")
    axis.set_xticks(np.arange(len(data.columns)), labels=[title(str(value)) for value in data.columns], rotation=25, ha="right")
    axis.set_yticks(np.arange(len(data.index)), labels=data.index)
    axis.set_title(heading)
    figure.colorbar(image, ax=axis, label=metric)
    for row_index, row in enumerate(data.to_numpy()):
        for col_index, effect in enumerate(row):
            if np.isfinite(effect):
                star = "*" if probability.iloc[row_index, col_index] < 0.05 else ""
                color = "white" if abs(effect) > limit * 0.62 else "#172438"
                axis.text(col_index, row_index, f"{effect:+.1f}{star}", ha="center", va="center", color=color, fontsize=8)
    if probability.lt(0.05).any().any():
        figure.text(0.99, 0.01, "* Holm-adjusted p < 0.05", ha="right", fontsize=8)
    figure.tight_layout()
    save(figure, directory, name)


def significance_heatmap(directory: Path, effects: pd.DataFrame) -> None:
    if effects.empty:
        return
    eligible = effects[effects["family"].eq("context") & effects["effect"].notna()]
    if eligible.empty:
        return
    final = eligible[eligible["round"].eq(eligible["round"].max())].copy()
    final["comparison"] = final["model"] + " / " + final["candidate"].str.replace("_", " ")
    data = final.pivot(index="comparison", columns="dataset", values="effect") * 100
    probability = final.pivot(index="comparison", columns="dataset", values="p_holm").reindex_like(data)
    save_effect_heatmap(directory, "09-context-significance-heatmap", data, probability,
                        f"Context effects at round {final['round'].max()}", "Paired accuracy difference (pp)")


def parametric_recall_heatmap(directory: Path, effects: pd.DataFrame) -> None:
    eligible = effects[effects["effect"].notna()]
    for (mode, context, anchor), panel in eligible.groupby(["mode", "context", "probe_target_round"]):
        coordinates = ["model", "dataset", "candidate", "reference"]
        data = panel.pivot(index=coordinates, columns="round", values="effect") * 100
        probability = panel.pivot(index=coordinates, columns="round", values="p_holm").reindex_like(data)
        data.index = [f"{title(model)} / {title(dataset)} / {title(candidate)} vs {title(reference)}"
                      for model, dataset, candidate, reference in data.index]
        source = "Fixed transcript" if mode == "offline" else "Online debate"
        save_effect_heatmap(
            directory, f"11-parametric-recall-{mode}-{context}-r{int(anchor)}", data, probability,
            f"{source}, {title(context)} · claims observed by round {int(anchor)}", "Paired absent-claim recall difference (pp)",
        )


def generate_figures(
    directory: Path,
    rounds: pd.DataFrame,
    information: pd.DataFrame,
    contrasts: pd.DataFrame,
    config: dict,
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    variant = config.get("figure_variant", "default")
    if not rounds.empty and not rounds["variant"].eq(variant).any():
        variant = sorted(rounds["variant"].unique())[0]
    frames = [
        frame[frame["variant"].eq(variant)] if not frame.empty else frame
        for frame in (rounds, information, contrasts)
    ]
    recall = contrasts[contrasts["family"].eq("parametric_recall")] if "family" in contrasts else pd.DataFrame()
    specified_split = config.get("figure_split")
    splits = {split for frame in [*frames, recall] if not frame.empty for split in frame["split"].unique()}
    if specified_split is not None:
        splits &= {specified_split}
    if not splits:
        return
    primary = "main" if "main" in splits else min(splits)
    for split in sorted(splits):
        target = directory if split == primary else directory / split
        target.mkdir(parents=True, exist_ok=True)
        panel = [frame[frame["split"].eq(split)] if not frame.empty else frame for frame in frames]
        _render_split(target, *panel)
        if not recall.empty:
            parametric_recall_heatmap(target, recall[recall["split"].eq(split)])


def _render_split(directory: Path, rounds: pd.DataFrame, information: pd.DataFrame, contrasts: pd.DataFrame) -> None:
    if not rounds.empty:
        series_figure(directory, "01-roundwise-accuracy", rounds, "context", "Accuracy", "correct")
        series_figure(directory, "02-domain-dynamics", rounds, "dataset", "Accuracy", "correct", facet="context")
        series_figure(directory, "03-model-dynamics", rounds, "model", "Accuracy", "correct", facet="context")
        error_figure(directory, rounds)
        budget_columns = ["cumulative_input_tokens", "cumulative_output_tokens"]
        if set(budget_columns).issubset(rounds):
            measured = rounds.groupby(["context", "round"], as_index=False)[budget_columns + ["correct"]].mean()
            measured["tokens"] = measured[budget_columns].sum(axis=1)
            series_figure(
                directory, "08-accuracy-computation", measured[measured["tokens"].gt(0)], "context",
                "Accuracy", "correct", x="tokens", xlabel="Cumulative input and output tokens",
            )
    online = information[information["mode"].eq("debate")] if not information.empty else information
    offline = information[information["mode"].eq("offline")] if not information.empty else information
    information_figure(directory, online)
    utility_figure(directory, contrasts)
    series_figure(
        directory, "07-context-retention", online, "context", "Fraction of acquired claims present",
        "retention", facet="dataset",
    )
    series_figure(
        directory, "10-offline-replay-retention", offline, "context", "Fraction of acquired claims present",
        "retention", facet="dataset",
    )
    significance_heatmap(directory, contrasts)
