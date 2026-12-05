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
                  f"必去{config.attraction}，市内乘公交。请实际核算行程。")
        try:
            turn = await run_agent(prompt, tools, report=report)
        except Exception as exc:
            outcome = {"city": city, "operation": "agent_journey", "status": "error",
                       "code": type(exc).__name__}
        else:
            plan = turn.plan
            ready = (plan and plan.hotel is None and plan.visits
                     and any(visit.place.name == config.attraction for visit in plan.visits)
                     and plan.legs and plan.legs[-1].destination.name == config.station)
            outcome = {"city": city, "operation": "agent_journey", "status": "ok" if ready else "error",
                       "itinerary_status": plan.status if plan else None,
                       "code": "" if ready else "incomplete_journey",
                       "pending": plan.pending if plan else [], "conflicts": report.result_codes}
        results.append({**outcome, "trace": report.model_dump(mode="json")})
    return results


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--city", choices=list(CITIES))
    parser.add_argument("--with-agent", action="store_true", help="Also plan a public day trip with the configured model")
    parser.add_argument("--output", type=Path, default=Path(".runtime/online-amap.json"))
    args = parser.parse_args()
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
    print(f"报告：{args.output}")
    return int(any(row["status"] != "ok" for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
