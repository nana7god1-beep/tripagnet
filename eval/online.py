"""Small live Amap verification, using public locations in each configured city."""

import asyncio
import json
import os
from argparse import ArgumentParser
from datetime import datetime, time, timedelta
from pathlib import Path

from agent import model_provider, run_agent
from cities import CITIES
from observability import TurnTrace
from replan import resolve_place
from tools import AmapTools, ToolError, now
from validator import check_totals


def smoke(key, cities):
    results = []
    day = now().date() + timedelta(days=1)
    departure = datetime.combine(day, time(13))

    for city in cities:
        config = CITIES[city]
        tools = AmapTools(key, city)

        def record(operation, check):
            tools.begin_turn()
            try:
                fields = check()
            except (ToolError, ValueError) as exc:
                results.append({"city": city, "operation": operation, "status": "error",
                                "code": getattr(exc, "code", type(exc).__name__),
                                "message": str(exc)})
                return None
            else:
                results.append({"city": city, "operation": operation, "status": "ok", **fields})
                return fields

        places = {}

        def search(kind, name):
            place = resolve_place(tools, kind, name)
            if place.longitude is None or place.latitude is None:
                raise ToolError("missing_location", f"{name}缺少坐标")
            places[kind] = place
            return {"name": place.name, "id": place.id}

        record("poi_station", lambda: search("station", config.station))
        record("poi_attraction", lambda: search("attraction", config.attraction))

        def route(mode):
            if len(places) != 2:
                raise ToolError("blocked_by_poi", "需要先补齐路线端点")
            leg = tools.get_route(places["station"], places["attraction"], departure, mode)
            return {"minutes": leg.duration_min, "walking_m_known": leg.walking_m is not None,
                    "fare_known": leg.fare_fen is not None}

        for mode in ("walking", "transit"):
            record(mode, lambda: route(mode))
        record("forecast", lambda: {"dates": [entry.day.isoformat() for entry in tools.get_weather(day, day)]})
    return results


def assess_journey(city, day, plan):
    result = {"city": city, "operation": "agent_journey", "status": "error", "route_status": "missing",
              "itinerary_status": plan.status if plan else None, "adoptable": False, "human_review": "not_reviewed",
              "pending": plan.pending if plan else [], "conflicts": [issue.code for issue in plan.conflicts] if plan else []}
    if plan is None:
        return {**result, "code": "missing_itinerary"}
    result["admission"] = [{"venue": visit.place.name, "amount_fen": visit.admission_fen,
                            "evidence": visit.admission_evidence.model_dump(mode="json")}
                           for visit in plan.visits if visit.admission_evidence]
    config = CITIES[city]
    request = plan.request
    if (request.city != city or request.arrival != datetime.combine(day, time(8))
            or request.departure != datetime.combine(day, time(22))
            or request.station_in != config.station or request.station_out != config.station
            or request.attractions != [config.attraction] or request.needs_lodging or plan.hotel is not None
            or request.travelers != 2 or request.budget_fen != 100000 or request.rail_total_fen != 0
            or request.mode != "transit" or request.return_buffer_min < 45):
        return {**result, "code": "request_mismatch"}
    if plan.legs:
        first, last = plan.legs[0], plan.legs[-1]
        if (first.origin.name != config.station or first.start < request.arrival
                or last.destination.name != config.station
                or any(left.destination.id != right.origin.id or left.end > right.start
                       for left, right in zip(plan.legs, plan.legs[1:]))):
            return {**result, "route_status": "invalid", "code": "route_continuity"}
        if last.end > request.departure - timedelta(minutes=request.return_buffer_min):
            return {**result, "route_status": "invalid", "code": "return_buffer"}
        if (len(plan.visits) != 1 or plan.visits[0].place.name != config.attraction or plan.visits[0].day != day
                or not any(leg.destination.id == plan.visits[0].place.id and leg.end <= plan.visits[0].start
                           for leg in plan.legs)
                or not any(leg.origin.id == plan.visits[0].place.id and leg.start >= plan.visits[0].end
                           for leg in plan.legs)):
            return {**result, "route_status": "invalid", "code": "visit_connection"}
        result["route_status"] = "ok"
    if issue := next(iter(check_totals(plan)), None):
        return {**result, "code": issue.code}
    if plan.status == "partial":
        return {**result, "status": "partial", "code": "pending_evidence"}
    if plan.status == "infeasible":
        return {**result, "code": "infeasible_itinerary"}
    if result["route_status"] != "ok" or not plan.can_adopt:
        return {**result, "code": "incomplete_itinerary"}
    if plan.expired_venue_names(now()):
        return {**result, "status": "partial", "code": "venue_check_expired"}
    return {**result, "status": "ok", "code": "", "adoptable": True}


async def journeys(key, cities):
    results = []
    day = now().date() + timedelta(days=1)
    if day.weekday() == 1:
        day += timedelta(days=1)
    for city in cities:
        config = CITIES[city]
        tools = AmapTools(key, city)
        report = TurnTrace()
        prompt = (f"{day} 两个人在{city}当日往返。08:00 到{config.station}，"
                  f"22:00 还是从该站返程。预算1000元，已购城际票不计入本次预算，不住酒店。"
                  f"必去{config.attraction}，市内乘公交，至少提前45分钟到返程站。请实际核算行程。")
        try:
            turn = await run_agent(prompt, tools, report=report, execution="compact")
        except Exception as exc:
            outcome = {**assess_journey(city, day, None), "code": type(exc).__name__}
        else:
            outcome = assess_journey(city, day, turn.plan)
        results.append({**outcome, "trace": report.model_dump(mode="json")})
    return results


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--city", choices=list(CITIES))
    parser.add_argument("--with-agent", action="store_true", help="Also plan a public day trip with the configured model")
    parser.add_argument("--require-adoptable", action="store_true", help="Require the online itinerary to pass adoption checks")
    parser.add_argument("--output", type=Path, default=Path(".runtime/online-amap.json"))
    args = parser.parse_args()
    if args.require_adoptable and not args.with_agent:
        parser.error("--require-adoptable 须与 --with-agent 一起使用")
    key = os.getenv("AMAP_KEY")
    if not key:
        raise SystemExit("高德联调需要 AMAP_KEY。")
    cities = [args.city] if args.city else list(CITIES)
    if args.with_agent and not model_provider():
        raise SystemExit("综合联调需要配置模型密钥。")
    rows = smoke(key, cities)
    if args.with_agent:
        rows.extend(asyncio.run(journeys(key, cities)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for row in rows:
        print(row["city"], row["operation"], row["status"], row.get("code", ""))
    plans = [row for row in rows if row["operation"] == "agent_journey"]
    interfaces = [row for row in rows if row["operation"] != "agent_journey"]
    print(f"接口通过 {sum(row['status'] == 'ok' for row in interfaces)}/{len(interfaces)}")
    if plans:
        print(f"往返接驳通过 {sum(row['route_status'] == 'ok' for row in plans)}/{len(plans)}"
              f" · 自动校验可采用 {sum(row['adoptable'] for row in plans)}/{len(plans)} · 人工复核 0/{len(plans)}")
    print(f"报告：{args.output}")
    failed = any(row["status"] != "ok" for row in interfaces) or any(
        row["status"] == "error" or row["route_status"] != "ok" or (args.require_adoptable and not row["adoptable"])
        for row in plans
    )
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
