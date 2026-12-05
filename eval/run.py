import argparse
import json
from datetime import date
from pathlib import Path
from time import perf_counter

from models import TripRequest
from replan import change_request, plan_trip
from tools import FixtureTools, ToolError

CASES = Path(__file__).with_name("cases.jsonl")


class EvaluationTools(FixtureTools):
    def __init__(self, fault=None):
        super().__init__()
        self.fault = fault
        name = "杭州西湖博物馆·西博馆区"
        if fault == "holiday":
            self.rules[name].exceptions[date(2026, 12, 8)] = self.rules[name].hours
        elif fault == "unknown_rule":
            del self.rules[name]

    def _route(self, *args):
        if self.fault in {"timeout", "no_route"}:
            raise ToolError(self.fault, "评测注入的交通查询失败")
        option = super()._route(*args)
        return option.model_copy(update={"fare_fen": None}) if self.fault == "missing_fare" else option


def matches(case, plan, previous):
    """Score against scenario labels with a separate check of the output timeline."""
    if plan.status != case["expected"]:
        return False
    if "code" in case and case["code"] not in {issue.code for issue in plan.conflicts}:
        return False
    if "pending" in case and case["pending"] not in plan.pending:
        return False
    if "known_fen" in case and case["known_fen"] != plan.known_fen:
        return False
    if case.get("locked") and (not plan.hotel or plan.hotel.id != previous.hotel.id):
        return False
    if "day" in case and (not plan.visits or plan.visits[0].day.isoformat() != case["day"]):
        return False
    if "time" in case and (not plan.visits or plan.visits[0].start.strftime("%H:%M") != case["time"]):
        return False
    if plan.status == "ready":
        if len(plan.visits) != len(plan.request.attractions) or plan.known_fen > plan.request.budget_fen:
            return False
        if (plan.request.departure - plan.legs[-1].end).total_seconds() < plan.request.return_buffer_min * 60:
            return False
        for visit in plan.visits:
            hours = visit.rule.exceptions.get(visit.day, visit.rule.hours)
            if hours is None or (visit.day not in visit.rule.exceptions and
                                 visit.day.weekday() in visit.rule.closed_weekdays):
                return False
            if not (hours.opens <= visit.start.time() <= hours.last_entry and visit.end.time() <= hours.closes):
                return False
    return True


def route_count(tools):
    return sum(event.tool == "get_route" for event in tools.trace)


def evaluate():
    rows = []
    for line in CASES.read_text().splitlines():
        case = json.loads(line)
        tools = EvaluationTools(case.get("fault"))
        request = TripRequest.demo(**case.get("request", {}))
        previous = None
        baseline = None
        if "change" in case:
            previous = plan_trip(request, tools)
            request = change_request(request, case["change"])
            # Both arms start from the same first-turn data. Full replan
            # recomputes route legs but shares the same static facts and quotes.
            full = EvaluationTools(case.get("fault"))
            full.cache.update({key: value for key, value in tools.cache.items() if key[0] != "get_route"})
            baseline = plan_trip(request, full)
        tools.trace.clear()
        start = perf_counter()
        plan = plan_trip(request, tools, previous)
        row = {
            "case": case["id"], "group": case["group"],
            "expected": case["expected"], "actual": plan.status,
            "matched": matches(case, plan, previous),
            "routes": route_count(tools), "elapsed_ms": round((perf_counter() - start) * 1000, 2),
            "visits": [visit.start.isoformat() for visit in plan.visits],
            "conflicts": sorted({issue.code for issue in plan.conflicts}),
        }
        if baseline is not None:
            row["full_plan_routes"] = route_count(full)
            row["full_plan_matched"] = matches(case, baseline, previous)
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description="Run frozen offline itinerary cases")
    parser.add_argument("--output", type=Path, default=Path(".runtime/eval.json"))
    args = parser.parse_args()
    rows = evaluate()
    pairs = [row for row in rows if "full_plan_routes" in row]
    print(f"场景符合预期：{sum(row['matched'] for row in rows)}/{len(rows)}")
    print(f"改期路段查询：局部 {sum(row['routes'] for row in pairs)} 次 / 全量 {sum(row['full_plan_routes'] for row in pairs)} 次")
    for row in rows:
        if not row["matched"]:
            print(f"未符合预期：{row}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")
    print(f"逐题结果：{args.output}")
    return int(any(not row["matched"] for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
