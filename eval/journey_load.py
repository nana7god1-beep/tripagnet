"""Exercise whole itinerary scheduling while public lookups compete for the same simulated upstream."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path
from random import Random
from threading import Lock
from time import monotonic, sleep

from capacity import ProviderBusy, RequestRate, SharedLookup
from eval.multi_city import SimulatedAmap, p95, workload
from models import TripRequest
from replan import plan_trip
from tools import FixtureTools, ToolError


class LoadedJourneyTools(FixtureTools):
    def __init__(self, city, lookup, provider, deadline):
        super().__init__(city)
        self.lookup = lookup
        self.provider = provider
        self.deadline = deadline

    def _route(self, origin, dest, start, mode, less_walking):
        key = ("journey-route", self.city, origin.id, dest.id, start, mode, less_walking)
        base = super()._route

        def fetch():
            with self.provider("journey", mode == "transit", self.deadline):
                return base(origin, dest, start, mode, less_walking)

        try:
            return self.lookup.get(key, 90, fetch, deadline=self.deadline)
        except ProviderBusy as exc:
            raise ToolError("busy", str(exc)) from None


class BackgroundAmap(SimulatedAmap):
    def __init__(self, lookup, query, provider, deadline):
        track = lambda: provider("background", query.kind == "transit", deadline)
        super().__init__(lookup, query, track, degraded=False)
        self._deadline = deadline

    def execute(self):
        path, api, params = self.query.arguments()
        return self._request(path, api_version=api, background=True, **params)


def request_for(index, hot_city):
    city = "杭州" if index % 4 < 3 else "上海"
    if hot_city == "上海":
        city = "上海" if city == "杭州" else "杭州"
    base = TripRequest.demo(city=city)
    if index % 9 == 0:
        return TripRequest.model_validate({
            **base.model_dump(), "departure": base.departure.replace(day=7, hour=21),
            "hotel_name": None, "hotel_locked": False, "hotel_total_fen": None,
        })
    return TripRequest.model_validate({
        **base.model_dump(), "arrival": base.arrival + timedelta(minutes=15 * (index % 5 if index % 3 == 0 else 0)),
    })


def experiment(profile, seed):
    from contextlib import contextmanager

    lookup = SharedLookup(max_inflight=4, background_inflight=None if profile == "cold_fifo" else 2)
    budget = RequestRate(25)
    count_lock = Lock()
    attempts = Counter()
    epoch = monotonic() + .15
    background = workload(96, seed)
    journeys = list(range(36))
    jobs = [("journey", index) for index in journeys] + [("background", req) for req in background]
    Random(seed).shuffle(jobs)
    staggered = profile in {"staggered", "shift"}
    slow = profile == "slow"

    @contextmanager
    def provider(source, transit, deadline):
        budget.acquire(deadline=deadline)
        if monotonic() >= deadline:
            raise ProviderBusy("本轮地图预算已到期")
        with count_lock:
            attempts[source] += 1
        if source == "journey":
            sleep(.12 if slow and transit else .036)
        elif slow and transit:
            sleep(.09)
        yield

    def launch(item):
        i, (kind, value) = item
        start = epoch + (i * .024 if staggered else 0)
        sleep(max(start - monotonic(), 0))
        began = monotonic()
        deadline = began + 1.15
        if kind == "background":
            tool = BackgroundAmap(lookup, value, provider, deadline)
            try:
                tool.execute()
            except ToolError as exc:
                status = exc.code
            else:
                status = "ok"
            return {"kind": kind, "city": value.city, "status": status, "ms": (monotonic()-began)*1000}

        hot_city = "上海" if profile == "shift" and i > len(jobs)//2 else "杭州"
        request = request_for(value, hot_city)
        tools = LoadedJourneyTools(request.city, lookup, provider, deadline)
        plan = plan_trip(request, tools)
        if plan.status == "ready":
            status = "complete"
        elif plan.status == "partial" and (plan.visits or plan.prechecked_stops):
            status = "useful_partial"
        elif plan.status == "infeasible":
            status = "infeasible"
        else:
            status = "no_usable_plan"
        return {"kind": kind, "city": request.city, "status": status, "ms": (monotonic()-began)*1000,
                "conflicts": sorted({issue.code for issue in plan.conflicts})}

    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        rows = list(pool.map(launch, enumerate(jobs)))
    planned = [row for row in rows if row["kind"] == "journey"]
    public = [row for row in rows if row["kind"] == "background"]
    result = {
        "profile": profile, "journeys": len(planned), "background": len(public),
        "background_cities": sorted({row["city"] for row in public}),
        "journey_cities": sorted({row["city"] for row in planned}),
        "journey_statuses": dict(Counter(row["status"] for row in planned)),
        "background_statuses": dict(Counter(row["status"] for row in public)),
        "peak_inflight": lookup.stats()["peak"], "background_rejected": lookup.stats()["background_rejected"], "simulated_http_attempts": dict(attempts),
        "journey_p95_ms": p95([row["ms"] for row in planned]),
        "completed_p95_ms": p95([row["ms"] for row in planned if row["status"] == "complete"]),
        "rows": rows,
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--output", type=Path, default=Path(".runtime/journey-load.json"))
    args = parser.parse_args()
    profiles = [experiment(profile, args.seed) for profile in ("cold_fifo", "cold", "slow", "staggered", "shift")]
    report = {"source": "local_simulated_upstream", "seed": args.seed, "inflight_limit": 4,
              "background_inflight_when_reserved": 2,
              "physical_attempts_per_second": 25, "profiles": profiles}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for row in profiles:
        print(f"{row['profile']} · {row['journey_statuses']} · 行程 P95 {row['journey_p95_ms']} ms · 实际模拟调用 {row['simulated_http_attempts']}")
    print(f"报告 {args.output}")


if __name__ == "__main__":
    main()
