"""Optional comparison with direct model generation on the same fixture facts."""

import asyncio
import json
from datetime import datetime, time, timedelta
from pathlib import Path

from agentscope.agent import Agent, ReActConfig
from agentscope.message import Msg, TextBlock
from pydantic import BaseModel

from agent import configured_model, model_provider
from eval.run import CASES, EvaluationTools
from models import Status, TripRequest
from replan import plan_trip
from tools import FIXTURES, ToolError


class Slot(BaseModel):
    name: str
    start: datetime


class Schedule(BaseModel):
    status: Status
    visits: list[Slot]


def grade(proposal, request, tools, expected):
    """Check the proposed slots against the fixture world, without repairing them."""
    if proposal.status != expected:
        return False
    if proposal.status == "infeasible":
        return not proposal.visits
    if sorted(slot.name for slot in proposal.visits) != sorted(request.attractions):
        return False
    mapping = {place.name: place for place in tools.places.values()}
    hotel = mapping[request.hotel_name]
    station = mapping[request.station_in]
    spent = (request.hotel_total_fen or 0) + request.rail_total_fen
    req_dates = set(request.dates)
    if any(slot.start.date() not in req_dates or slot.start.tzinfo for slot in proposal.visits):
        return False
    for day in request.dates:
        location = hotel
        cursor = datetime.combine(day, time(9))
        walking = 0

        def travel(target):
            nonlocal location, spent, walking, cursor
            leg = tools.get_route(location, target, cursor, request.mode)
            cursor = leg.end
            location = target
            spent += (leg.fare_fen or 0) * request.travelers
            walking += leg.walking_m or 0

        if day == request.arrival.date():
            cursor = request.arrival
            location = station
            travel(hotel)
        for slot in sorted((s for s in proposal.visits if s.start.date() == day), key=lambda s: s.start):
            place = mapping[slot.name]
            rule = tools.rules[slot.name]
            hours = rule.exceptions.get(day, rule.hours)
            if hours is None or (day not in rule.exceptions and day.weekday() in rule.closed_weekdays):
                return False
            travel(place)
            end = slot.start + timedelta(minutes=rule.duration_min)
            if not (cursor <= slot.start and hours.opens <= slot.start.time() <= hours.last_entry
                    and end <= datetime.combine(day, hours.closes)):
                return False
            cursor = end
            spent += (rule.admission_fen or 0) * request.travelers
        travel(hotel)
        if cursor.date() != day:
            return False
        if day == request.departure.date():
            travel(mapping[request.station_out])
            if cursor > request.departure - timedelta(minutes=request.return_buffer_min):
                return False
        if request.walk_limit_m is not None and walking > request.walk_limit_m:
            return False
    return spent <= request.budget_fen


async def evaluate_llm():
    world = json.loads((FIXTURES / "hangzhou.json").read_text())
    model = configured_model()
    rows = []
    for line in CASES.read_text().splitlines():
        case = json.loads(line)
        if case["id"].startswith(("F", "R")):
            continue
        source = EvaluationTools(case.get("fault"))
        request = TripRequest.demo(**case.get("request", {}))
        rules = {name: source.rules[name].model_dump(mode="json") for name in request.attractions}
        context = {"request": request.model_dump(mode="json"), "world": world, "visit_rules": rules}
        agent = Agent(
            name="直接排程",
            model=model,
            react_config=ReActConfig(max_iters=2),
            system_prompt="""使用给定事实直接排程。只输出状态和每个必去景点的本地入场时间。
路线表每项依次为公交分钟、步行米、单人票价分，可双向使用。步行模式分钟为公交两倍、
步行米为公交分钟乘140，费用为零。入住酒店后再出行，每天从酒店出发并返回，
返程前经过酒店后去车站。非首日可从9点出发。日期例外覆盖每周闭馆。
用 ready 表示已给出符合约束的行程，partial 表示已给出时间但费用未知，
infeasible 表示条件冲突（此时不输出参观项）。""",
        )
        msg = Msg(name="benchmark", role="user", content=[TextBlock(text=json.dumps(context, ensure_ascii=False))])
        try:
            reply = await asyncio.wait_for(agent.reply(msg, structured_schema=Schedule), timeout=75)
            proposed = Schedule.model_validate(reply.structured_output)
            baseline_ok = grade(proposed, request, source, case["expected"])
            baseline_status = proposed.status
        except (RuntimeError, ValueError, TimeoutError, ToolError) as exc:
            baseline_ok = False
            baseline_status = type(exc).__name__
        result = plan_trip(request, source)
        checked = Schedule(status=result.status, visits=[Slot(name=v.place.name, start=v.start) for v in result.visits])
        rows.append({"case": case["id"], "direct": baseline_ok, "direct_status": baseline_status,
                     "checked": grade(checked, request, source, case["expected"])})
    return rows


def main():
    if not model_provider():
        raise SystemExit("对照实验需要 DEEPSEEK_API_KEY 或 DASHSCOPE_API_KEY。离线 30 题评测可直接运行 python -m eval.run。")
    rows = asyncio.run(evaluate_llm())
    path = Path(".runtime/llm_baseline.json")
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")
    print(f"直接生成 {sum(row['direct'] for row in rows)}/{len(rows)}"
          f" · 校验排程 {sum(row['checked'] for row in rows)}/{len(rows)} · {path}")


if __name__ == "__main__":
    main()
