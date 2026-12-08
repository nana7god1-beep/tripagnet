from types import SimpleNamespace

import pytest

from context import Conversation
from eval.compare import compare
from eval.dialogue import first_divergence, judge


def report(context, failures, fingerprint="frozen-v1"):
    rows = []
    for case, turn in (("D01", 1), ("D01", 2), ("D02", 1)):
        failure = (case, turn) in failures
        rows.append({
            "case": case, "turn": turn, "errors": ["status"] if failure else [],
            "failure_stage": "planner_or_data" if failure else None,
            "trace": {"elapsed_ms": 250, "context_chars": 120},
        })
    return {"mode": "live", "context": context, "workload_sha256": fingerprint,
            "models": ["fixture"], "input_tokens": 90 if context == "recent" else 80,
            "output_tokens": 20, "rows": rows}


def test_report_counts_one_first_failure_and_one_cascade_per_case():
    recent = report("recent", {("D01", 1), ("D01", 2)})
    draft = report("draft-only", {("D02", 1)})
    text = compare(recent, draft)
    assert "首个失败" in text and "后续失败" in text
    assert "D01 第 1 轮" in text and "D01 第 2 轮" in text
    assert "91.7%" not in text


def test_comparison_requires_same_fixtures_and_same_case_order():
    report_a = report("recent", set())
    other = report("draft-only", set(), fingerprint="different")
    with pytest.raises(ValueError, match="工作负载"):
        compare(report_a, other)
    same = report("draft-only", set())
    same["rows"].reverse()
    with pytest.raises(ValueError, match="用例"):
        compare(report_a, same)


def test_first_divergence_distinguishes_missing_tool_from_planner_conflict():
    assert first_divergence(["status"], [], {}, "completed") == "tool_selection"
    assert first_divergence(["status"], ["build_itinerary"], {}, "completed") == "planner_or_data"
    assert first_divergence(["draft.budget_fen"], ["remember_constraints"], {}, "completed") == "context_or_fields"


def test_read_only_evaluation_detects_draft_changes_without_a_new_plan():
    state = Conversation(draft={"travelers": 2})
    result = SimpleNamespace(plan=None, conversation=state.remember({"preference": "less_walking"}),
                             trace=SimpleNamespace(queries=[]))
    assert judge({"plan": False, "read_only": True}, result, None, state) == ["draft_changed"]
