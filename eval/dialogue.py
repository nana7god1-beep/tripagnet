"""Evaluate the actual AgentScope tool loop with replayed or live model responses."""

import argparse
import asyncio
import json
from collections import Counter
from datetime import date, timedelta
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from agentscope.message import TextBlock, ToolCallBlock
from agentscope.model import ChatResponse

from agent import EXECUTIONS, model_provider, run_agent
from demo import ReplayModel
from models import TripRequest
from observability import TurnTrace
from replan import plan_trip
from session import PlanStore
from tools import FIXTURES, FixtureTools, ToolError

CASES = Path(__file__).with_name("dialogue_cases.jsonl")
HOLDOUT_CASES = Path(__file__).with_name("dialogue_holdout.jsonl")
REQUIREMENT_CASES = Path(__file__).with_name("dialogue_requirements.jsonl")
SUITES = {"regression": CASES, "holdout": HOLDOUT_CASES, "requirements": REQUIREMENT_CASES}
FIXED_TRAVEL_DATE = date(2026, 12, 5)


def workload_fingerprint(cases):
    fingerprint = sha256(FIXED_TRAVEL_DATE.isoformat().encode())
    fingerprint.update(json.dumps(cases, ensure_ascii=False, sort_keys=True).encode())
    for path in sorted(FIXTURES.glob("*.json")):
        fingerprint.update(path.name.encode())
        fingerprint.update(path.read_bytes())
    return fingerprint.hexdigest()


def load_cases(selected=None, suite="regression"):
    source = SUITES[suite]
    cases = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
    if not selected:
        return cases
    unknown = set(selected) - {case["id"] for case in cases}
    if unknown:
        raise ValueError(f"未知用例 {'、'.join(sorted(unknown))}")
    return [case for case in cases if case["id"] in selected]


def first_divergence(errors, called_tools, expected, trace_status):
    if not errors:
        return None
    if trace_status != "completed":
        return "agent_or_provider"
    if ("tool" in errors or ("status" in errors and "build_itinerary" not in called_tools)
            or (expected.get("draft") and "build_itinerary" not in called_tools)):
        return "tool_selection"
    if any(error.startswith(("draft.", "request.")) for error in errors) or {"hotel_not_kept", "draft_changed"} & set(errors):
        return "context_or_fields"
    if "reply_missing_clarification" in errors:
        return "clarification"
    if "unexpected_version" in errors:
        return "unexpected_commit"
    if any(error in errors for error in ("status", "conflict", "query", "forbidden_query", "lodging", "pending", "hotel_address")):
        return "planner_or_data"
    return "itinerary_mismatch"



class DialogueReplay(ReplayModel):
    def __init__(self, call, answer=None):
        super().__init__(None)
        self.calls = [call] if isinstance(call[0], str) else call
        self.answer = answer or "已完成本轮查询，请参阅结果。"

    async def __call__(self, *args, **kwargs):
        if not self.calls:
            return ChatResponse(content=[TextBlock(text=self.answer)], is_last=True)
        calls, self.calls = self.calls, []
        blocks = [ToolCallBlock(id=f"replay-tool-{i}", name=name, input=json.dumps(inputs, ensure_ascii=False))
                  for i, (name, inputs) in enumerate(calls)]
        return ChatResponse(content=blocks, is_last=True)


class DialogueTools(FixtureTools):
    def __init__(self, city, fault):
        super().__init__(city)
        self.fault = None
        if fault == "ambiguous_hotel":
            districts = {"杭州": ("西湖商圈", "东站商圈"), "上海": ("浦东商圈", "虹桥商务区")}
            for key, address in zip(("lakeside", "station"), districts[city]):
                self.places[key] = self.places[key].model_copy(update={"name": "湖滨酒店", "address": address})

    def _route(self, *args):
        if self.fault == "timeout":
            raise ToolError("timeout", "模拟地图超时")
        return super()._route(*args)


def judge(expected, result, previous, previous_state=None):
    """Use observable behavior and human-authored assertions, independent of model wording."""
    plan = result.plan
    errors = []
    if expected.get("plan") is False and plan is not None:
        errors.append("unexpected_version")
    if expected.get("read_only") and previous_state is not None and result.conversation.draft != previous_state.draft:
        errors.append("draft_changed")
    if "reply_any" in expected and not any(word in result.answer for word in expected["reply_any"]):
        errors.append("reply_missing_clarification")
    if not all(any(word in result.answer for word in group) for group in expected.get("reply_all", [])):
        errors.append("reply_missing_clarification")
    if "status" in expected and (plan is None or plan.status != expected["status"]):
        errors.append("status")
    if "tool" in expected and not any(step.kind == "tool" and step.name == expected["tool"]
                                       for step in result.trace.steps):
        errors.append("tool")
    if "query" in expected and not any(query.tool == expected["query"] for query in result.trace.queries):
        errors.append("query")
    if any(query.tool == expected.get("forbidden_query") for query in result.trace.queries):
        errors.append("forbidden_query")
    for field, value in expected.get("draft", {}).items():
        if result.conversation.draft.get(field) != value:
            errors.append(f"draft.{field}")
    if plan:
        if "lodging" in expected and bool(plan.hotel) != expected["lodging"]:
            errors.append("lodging")
        if "hotel_address" in expected and (not plan.hotel or plan.hotel.address != expected["hotel_address"]):
            errors.append("hotel_address")
        if expected.get("keep_hotel"):
            old_hotel = previous.hotel if previous else None
            if (plan.request.hotel_name != (previous.request.hotel_name if previous else None)
                    or (old_hotel is not None and (plan.hotel is None or plan.hotel.id != old_hotel.id))):
                errors.append("hotel_not_kept")
        if "conflict" in expected and expected["conflict"] not in {item.code for item in plan.conflicts}:
            errors.append("conflict")
        if "pending" in expected and expected["pending"] not in plan.pending:
            errors.append("pending")
        visits = {visit.place.name: visit.day.isoformat() for visit in plan.visits}
        for name, day in expected.get("visits", {}).items():
            if visits.get(name) != day:
                errors.append(f"visit.{name}")
        actual = plan.request.model_dump(mode="json")
        for name, value in expected.get("request", {}).items():
            if actual.get(name) != value:
                errors.append(f"request.{name}")
        if expected.get("route_constraints"):
            request = plan.request
            if (not plan.legs or plan.legs[-1].end > request.departure - timedelta(minutes=request.return_buffer_min)
                    or plan.legs[-1].destination.name != request.station_out):
                errors.append("return_buffer")
            days = (tuple(leg.walking_m for leg in plan.legs if leg.start.date() == day) for day in request.dates)
            if request.walk_limit_m is not None and any(
                    None in distances or sum(distances) > request.walk_limit_m for distances in days):
                errors.append("walk_limit")
    return errors


async def evaluate_dialogues(*, live=False, context="recent", cases=None, execution="standard", trial=1,
                             capture_outcome=False):
    rows = []
    with TemporaryDirectory(prefix="trip-dialogue-") as root:
        for case in cases if cases is not None else load_cases():
            city = case.get("city", "杭州")
            tools = DialogueTools(city, case.get("fault"))
            store = PlanStore(Path(root))
            if "seed" in case:
                seed = plan_trip(TripRequest.demo(city=city, **case["seed"]), FixtureTools(city))
                store.save(case["id"], seed)
            for number, item in enumerate(case["turns"], 1):
                # Each turn opens a new store to exercise recovery from saved files.
                store = PlanStore(Path(root))
                previous, state = store.snapshot(case["id"])
                tools.begin_turn()
                tools.fault = item.get("fault")
                trace = TurnTrace()
                observed = None
                try:
                    result = await run_agent(
                        item["message"], tools, previous, conversation=state, report=trace,
                        model=None if live else DialogueReplay(item.get("calls", item.get("call")), item.get("reply")),
                        include_recent=context == "recent", as_of=FIXED_TRAVEL_DATE, execution=execution,
                    )
                except Exception as exc:
                    errors = [type(exc).__name__]
                else:
                    errors = judge(item["expected"], result, previous, state)
                    if capture_outcome:
                        plan = result.plan
                        observed = {"answer": result.answer, "plan_status": plan.status if plan else None,
                                    "pending": plan.pending if plan else [],
                                    "draft": result.conversation.draft,
                                    "baseline_visits": [{"name": visit.place.name, "start": visit.start.isoformat()}
                                                        for visit in previous.visits] if previous else [],
                                    "request": plan.request.model_dump(mode="json") if plan else None,
                                    "visits": [{"name": visit.place.name, "start": visit.start.isoformat()}
                                               for visit in plan.visits] if plan else [],
                                    "legs": [leg.model_dump(mode="json", include={"start", "duration_min", "walking_m"})
                                             for leg in plan.legs] if plan else []}
                    store.commit_turn(case["id"], state.revision, previous.version if previous else 0,
                                      result.conversation, result.plan)
                called = [step.name for step in trace.steps if step.kind == "tool"]
                rows.append({"case": case["id"], "turn": number, "trial": trial, "errors": errors, "expected": item["expected"],
                             "failure_stage": first_divergence(errors, called, item["expected"], trace.status),
                             "trace": trace.model_dump(mode="json")})
                if capture_outcome:
                    rows[-1].update(city=city, observed=observed)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Use the configured model with frozen map data")
    parser.add_argument("--context", choices=["recent", "draft-only"], default="recent")
    parser.add_argument("--case", action="append", help="Only run the selected case ID; option is repeatable")
    parser.add_argument("--execution", choices=EXECUTIONS, default="standard")
    parser.add_argument("--suite", choices=SUITES, default="regression")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.live and not model_provider():
        raise SystemExit("真实模型评测需要 DEEPSEEK_API_KEY 或 DASHSCOPE_API_KEY。默认模式可离线复现。")
    mode = "live" if args.live else "replay"
    try:
        cases = load_cases(args.case, args.suite)
    except ValueError as exc:
        parser.error(str(exc))
    if not 1 <= args.repeats <= 5:
        parser.error("--repeats 须在 1–5")

    async def run():
        rows = []
        for trial in range(1, args.repeats + 1):
            rows.extend(await evaluate_dialogues(
                live=args.live, context=args.context, cases=cases, execution=args.execution, trial=trial,
                capture_outcome=args.suite == "requirements",
            ))
        return rows

    rows = asyncio.run(run())
    failed = Counter(row["case"] for row in rows if row["errors"])
    failed_trials = {(row["trial"], row["case"]) for row in rows if row["errors"]}
    case_count = len(cases)
    model_steps = [step for row in rows for step in row["trace"]["steps"] if step["kind"] == "model"]
    solved = [row for row in rows if not row["errors"] and row["expected"].get("status") == "ready"]
    solved_steps = [step for row in solved for step in row["trace"]["steps"] if step["kind"] == "model"]
    report = {
        "mode": mode, "context": args.context, "execution": args.execution, "suite": args.suite,
        "repeats": args.repeats, "cases_passed": case_count - len(failed), "cases": case_count,
        "scenario_trials_passed": case_count * args.repeats - len(failed_trials),
        "turns_passed": sum(not row["errors"] for row in rows), "turns": len(rows),
        "model_calls": len(model_steps), "tool_calls": sum(
            step["kind"] == "tool" for row in rows for step in row["trace"]["steps"]),
        "input_tokens": sum(step["input_tokens"] or 0 for step in model_steps),
        "output_tokens": sum(step["output_tokens"] or 0 for step in model_steps),
        "cache_input_tokens": sum(step["cache_input_tokens"] or 0 for step in model_steps),
        "solved_plan_turns": len(solved),
        "calls_per_solved_plan": round(len(solved_steps)/len(solved), 2) if solved else None,
        "input_tokens_per_solved_plan": round(sum(step["input_tokens"] or 0 for step in solved_steps)/len(solved))
        if solved else None,
        "rows": rows,
    }
    report.update(workload_sha256=workload_fingerprint(cases), agent_scope=version("agentscope"),
                  travel_date=FIXED_TRAVEL_DATE.isoformat(),
                  models=sorted({row["trace"]["model"] for row in rows if row["trace"]["model"]}))
    labels = []
    if args.execution != "standard":
        labels.append(args.execution)
    if args.suite != "regression":
        labels.append(args.suite)
    if args.case:
        labels.append("subset")
    if args.repeats > 1:
        labels.append(f"x{args.repeats}")
    suffix = "-" + "-".join(labels) if labels else ""
    output = args.output or Path(f".runtime/dialogue-{mode}-{args.context}{suffix}.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{mode} / {args.context} / {args.execution}：{report['cases_passed']}/{case_count} 场景，"
          f"{report['turns_passed']}/{len(rows)} 轮。明细：{output}")
    if failed:
        for row in rows:
            if row["errors"]:
                print(f"{row['case']} 第 {row['trial']} 次试跑、第 {row['turn']} 轮：{', '.join(row['errors'])}")
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
