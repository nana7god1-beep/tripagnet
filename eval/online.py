"""Small live Amap verification, using public locations in each configured city."""

import json
import os
from argparse import ArgumentParser
from datetime import datetime, time, timedelta
from pathlib import Path

from cities import CITIES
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


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--city", choices=list(CITIES))
    parser.add_argument("--output", type=Path, default=Path(".runtime/online-amap.json"))
    args = parser.parse_args()
    key = os.getenv("AMAP_KEY")
    if not key:
        raise SystemExit("高德联调需要 AMAP_KEY。")
    rows = smoke(key, [args.city] if args.city else CITIES)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for row in rows:
        print(row["city"], row["operation"], row["status"], row.get("code", ""))
    print(f"报告：{args.output}")
    return int(any(row["status"] != "ok" for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
