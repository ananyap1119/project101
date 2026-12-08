"""Render a results document as Markdown (used by the CLI and pasted into the README)."""
from __future__ import annotations

from typing import Any

_LABELS = {"baseline": "Screenshot baseline", "optimized": "DOM-grounded"}


def _fmt(value: Any, spec: str = "", missing: str = "n/a") -> str:
    return missing if value is None else format(value, spec)


def render_markdown(doc: dict[str, Any]) -> str:
    config, summary = doc["config"], doc.get("summary", {})
    per_agent = summary.get("per_agent", {})
    lines = [
        f"Run `{doc['run_id']}` · suite `{doc['suite']['suite']}` v{doc['suite']['version']} · "
        f"{len(doc['tasks'])} tasks × {config['trials']} trial(s) · model `{config['model']}`"
        + (f" via `{config['llm_host']}`" if config.get("llm_host") else "")
        + f" · commit `{doc['environment'].get('git_commit') or 'unknown'}` · status **{doc['status']}**",
        "",
    ]
    if config["provider"] == "scripted":
        lines += [
            "> **Scripted self-test, not a model run.** Actions were replayed from the reference "
            "solutions, so completion is 100 % by construction and tokens/cost are zero. "
            "This validates the harness only.",
            "",
        ]
    lines += [
        "| Agent | Tasks completed | Mean latency / task | Median latency | Mean steps | "
        "Mean input tok | Mean output tok | Mean total tok / task | Mean cost / task |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for arm, stats in per_agent.items():
        cost = stats["cost_usd_mean"]
        lines.append(
            f"| {_LABELS.get(arm, arm)} | {stats['successes']}/{stats['trials']} "
            f"({stats['completion_rate']:.0%}) | {_fmt(stats['latency_s_mean'], '.1f')} s | "
            f"{_fmt(stats['latency_s_median'], '.1f')} s | {_fmt(stats['steps_mean'], '.1f')} | "
            f"{_fmt(stats['input_tokens_mean'], ',.0f')} | {_fmt(stats['output_tokens_mean'], ',.0f')} | "
            f"{_fmt(stats['total_tokens_mean'], ',.0f')} | "
            f"{'n/a' if cost is None else f'${cost:.5f}'} |"
        )
    comparison = summary.get("comparison") or {}
    if comparison and config["provider"] != "scripted":
        lines += [
            "",
            f"Baseline ÷ DOM-grounded (all trials): tokens **{_fmt(comparison['tokens_ratio'])}×**, "
            f"latency **{_fmt(comparison['latency_ratio'])}×**, cost **{_fmt(comparison['cost_ratio'])}×**; "
            f"completion-rate difference {comparison['completion_rate_delta']:+.0%} (DOM − baseline).",
        ]

    lines += ["", "| Task | Site | " + " | ".join(_LABELS.get(a, a) for a in per_agent) + " |",
              "|---|---|" + "---|" * len(per_agent)]
    for row in doc.get("by_task", []):
        cells = []
        for arm in per_agent:
            cell = row["agents"].get(arm)
            cells.append(
                "—" if cell is None else
                f"{cell['successes']}/{cell['trials']} · {_fmt(cell['total_tokens_mean'], ',.0f')} tok · "
                f"{_fmt(cell['latency_s_mean'], '.1f')} s"
            )
        lines.append(f"| `{row['task_id']}` | {row['site']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)
