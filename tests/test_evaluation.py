import json

from eval.llm_baseline import Schedule, Slot, grade
from eval.run import CASES, EvaluationTools, evaluate
from models import TripRequest
from replan import plan_trip


def test_frozen_eval_and_direct_baseline_share_a_working_rubric():
    rows = evaluate()
    assert len(rows) == 30 and all(row["matched"] for row in rows)
    for line in CASES.read_text().splitlines():
        case = json.loads(line)
        if case["id"].startswith(("F", "R")):
            continue
        tools = EvaluationTools(case.get("fault"))
        request = TripRequest.demo(**case.get("request", {}))
        result = plan_trip(request, tools)
        proposal = Schedule(status=result.status, visits=[
            Slot(name=visit.place.name, start=visit.start) for visit in result.visits
        ])
        assert grade(proposal, request, tools, case["expected"]), case["id"]
