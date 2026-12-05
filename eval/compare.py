"""Compare two runs on the same frozen dialogues."""

import json
from argparse import ArgumentParser
from math import ceil
from pathlib import Path


def _first_failures(rows):
    first, later = [], []
    seen = set()
    for row in rows:
        if row["errors"]:
            (later if row["case"] in seen else first).append(row)
            seen.add(row["case"])
    return first, later


def _summary(report):
    rows = report["rows"]
    first, later = _first_failures(rows)
    case_count = len({row["case"] for row in rows})
    latencies = sorted(row["trace"]["elapsed_ms"] for row in rows)
    p95 = latencies[ceil(len(latencies) * .95) - 1] if latencies else 0
    return (
        f"| {report['context']} | {case_count - len(first)}/{case_count} | "
        f"{len(rows) - len(first) - len(later)}/{len(rows)} | {len(first)} | {len(later)} | "
        f"{report['input_tokens']} | {report['output_tokens']} | "
        f"{sum(row['trace']['context_chars'] for row in rows)} | {p95:.1f} |"
    )


def compare(left, right):
    if not left.get("workload_sha256") or left["workload_sha256"] != right.get("workload_sha256"):
        raise ValueError("工作负载或样例数据不同，无法比较")
    if any(left.get(name) != right.get(name) for name in ("mode", "models", "agent_scope")):
        raise ValueError("运行模式、模型或 AgentScope 版本不同，无法比较")
    if left["context"] == right["context"]:
        raise ValueError("请选择两种不同的上下文配置")
    if [(row["case"], row["turn"]) for row in left["rows"]] != [
        (row["case"], row["turn"]) for row in right["rows"]
    ]:
        raise ValueError("用例或轮次不同，无法配对")
    mode = "真实模型" if left["mode"] == "live" else "模型工具调用回放"
    text = [
        "# 旅游助手多轮上下文对照",
        "",
        f"运行模式为{mode}，模型为 {', '.join(left['models']) or '未返回模型标识'}。",
        "",
        "| 上下文 | 通过场景 | 通过轮次 | 首个失败 | 后续失败 | 输入 token | 输出 token | 上下文字符合计 | 轮次 P95 毫秒 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        _summary(left), _summary(right), "",
        "首个失败按每个场景中首次不符合验收的轮次记录。同场景的后续失败单列，便于复查是否受到早期状态偏差影响。",
        "",
    ]
    if left["mode"] == "replay":
        text.extend(["回放固定了工具调用，用于检验上下文构造和状态兑现。token 为预录适配器值。", ""])
    for report in (left, right):
        text.extend([f"## {report['context']} 的失败轮次", ""])
        first, later = _first_failures(report["rows"])
        if not first:
            text.extend(["所有轮次符合验收。", ""])
        for label, rows in (("首个失败", first), ("后续失败", later)):
            for row in rows:
                text.append(f"- {row['case']} 第 {row['turn']} 轮 · {label} · "
                            f"{row.get('failure_stage') or '待诊断'} · {', '.join(row['errors'])}")
        text.append("")
    return "\n".join(text)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("--output", type=Path, default=Path(".runtime/dialogue-comparison.md"))
    args = parser.parse_args()
    try:
        with args.left.open(encoding="utf-8") as left, args.right.open(encoding="utf-8") as right:
            report = compare(json.load(left), json.load(right))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(f"对照报告 {args.output}")


if __name__ == "__main__":
    main()
