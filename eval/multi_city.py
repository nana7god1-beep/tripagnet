"""Load the production Amap request path with deterministic, simulated multi-city traffic."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from math import ceil
from pathlib import Path
from random import Random
from threading import Event, Lock
from time import perf_counter, sleep
from uuid import uuid4

from capacity import SharedLookup
from tools import AmapTools, ToolError

# These region identifiers belong to the benchmark workload. No real map requests are sent.
CITIES = {
    "上海": ("310000", "021"), "北京": ("110000", "010"), "广州": ("440100", "020"),
    "深圳": ("440300", "0755"), "杭州": ("330100", "0571"), "成都": ("510100", "028"),
    "重庆": ("500000", "023"), "西安": ("610100", "029"), "南京": ("320100", "025"),
    "武汉": ("420100", "027"), "苏州": ("320500", "0512"), "厦门": ("350200", "0592"),
}
KINDS = ("transit", "walking", "poi", "weather")
PROFILES = ("normal", "cold_peak", "warm_peak", "degraded", "without_reuse")


@dataclass(frozen=True)
class Query:
    city: str
    kind: str
    variant: int

    @property
    def identity(self):
        return self.city, self.kind, self.variant

    def arguments(self):
        adcode, citycode = CITIES[self.city]
        if self.kind == "weather":
            return "weather/weatherInfo", "v3", {"city": adcode, "extensions": "all"}
        if self.kind == "poi":
            keyword = "火车站" if self.variant == 0 else f"区域内住宿-{self.variant}"
            return "place/text", "v5", {"region": adcode, "city_limit": "true", "keywords": keyword}
        offset = list(CITIES).index(self.city)
        origin = f"{105 + offset * .7:.6f},{28 + offset * .5:.6f}"
        dest = f"{106 + offset * .7 + self.variant * .001:.6f},{29 + offset * .5:.6f}"
        params = {"origin": origin, "destination": dest, "show_fields": "cost"}
        if self.kind == "transit":
            params.update(city1=citycode, city2=citycode, date="2026-12-07", time=f"{8 + self.variant % 11:02d}-00")
        return ("direction/walking" if self.kind == "walking" else "direction/transit/integrated"), "v5", params


def workload(count, seed):
    if not 48 <= count <= 256:
        raise ValueError("请求总数须在 48–256，至少覆盖每个城市的四类查询")
    rng = Random(seed)
    cities = list(CITIES)
    requests = [Query(city, kind, 0) for city in cities for kind in KINDS]
    for index in range(count - len(requests)):
        city = rng.choices(cities, weights=[17, 15, 11, 10, 10, 9, 7, 5, 5, 5, 3, 3])[0]
        kind = rng.choices(KINDS, weights=[45, 20, 25, 10])[0]
        variant = 0 if kind == "weather" or rng.random() < .55 else index + 1
        requests.append(Query(city, kind, variant))
    rng.shuffle(requests)
    return requests


class WithoutReuse(SharedLookup):
    def get(self, key, ttl, fetch, **kwargs):
        return super().get((uuid4(), key), ttl, fetch, **kwargs)


class SimulatedAmap(AmapTools):
    def __init__(self, lookup, query, track, *, degraded):
        super().__init__("load-simulation", lookup=lookup)
        self.query = query
        self.track = track
        self.degraded = degraded

    def _fetch(self, path, api_version, **params):
        with self.track():
            slow = self.degraded and self.query.kind == "transit"
            sleep(.14 if slow else {"transit": .048, "walking": .038, "poi": .026, "weather": .020}[self.query.kind])
            if self.degraded and self.query.kind == "poi" and self.query.city in {"北京", "广州", "成都"}:
                raise ToolError("rate_limited", "模拟上游接口限流")
            return {"simulated_city": self.query.city, "simulated_kind": self.query.kind, "request": params}

    def execute(self):
        path, api, query = self.query.arguments()
        return self._request(path, api_version=api, **query)


def distribution(rows, field):
    grouped = {}
    for row in rows:
        stats = grouped.setdefault(row[field], Counter())
        stats["requests"] += 1
        stats[row["status"]] += 1
    return {key: dict(value) for key, value in sorted(grouped.items())}


def p95(rows):
    if not rows:
        return None
    latencies = sorted(rows)
    return round(latencies[ceil(len(latencies) * .95) - 1], 1)


def experiment(requests, profile):
    if profile not in PROFILES:
        raise ValueError(f"未知负载 {profile}")
    lookup = WithoutReuse() if profile == "without_reuse" else SharedLookup()
    start_gate = Event()
    count_lock = Lock()
    calls = Counter()
    active = peak = 0

    def make_tool(query):
        @contextmanager
        def track():
            nonlocal active, peak
            with count_lock:
                calls[query.city] += 1
                active += 1
                peak = max(peak, active)
            try:
                yield
            finally:
                with count_lock:
                    active -= 1

        return SimulatedAmap(lookup, query, track, degraded=profile == "degraded")

    if profile == "warm_peak":
        seeds = list(dict.fromkeys(query for query in requests if query.variant == 0))
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda query: make_tool(query).execute(), seeds))
        calls.clear()
        peak = 0
    before = lookup.stats()

    def worker(item):
        index, query = item
        tool = make_tool(query)
        start_gate.wait(timeout=10)
        if profile == "normal":
            sleep(index % 12 * .04)
        started = perf_counter()
        try:
            response = tool.execute()
            status = "ok" if (response["simulated_city"], response["simulated_kind"]) == (query.city, query.kind) else "city_mismatch"
        except ToolError as exc:
            status = exc.code
        return {"city": query.city, "kind": query.kind, "status": status,
                "ms": (perf_counter() - started) * 1000}

    with ThreadPoolExecutor(max_workers=len(requests)) as pool:
        pending = [pool.submit(worker, item) for item in enumerate(requests)]
        start_gate.set()
        rows = [job.result() for job in pending]
    after = lookup.stats()
    statuses = dict(Counter(row["status"] for row in rows))
    return {"profile": profile, "requests": len(rows), "unique_keys": len({query.identity for query in requests}),
            "statuses": statuses, "upstream": sum(calls.values()), "upstream_by_city": dict(calls),
            "peak_upstream": peak, "joined": after["joined"] - before["joined"],
            "cache_hits": after["cached"] - before["cached"],
            "p95_ms": p95([row["ms"] for row in rows]),
            "p95_ok_ms": p95([row["ms"] for row in rows if row["status"] == "ok"]),
            "by_city": distribution(rows, "city"), "by_service": distribution(rows, "kind")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=int, default=120)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--output", type=Path, default=Path(".runtime/multi-city-load.json"))
    args = parser.parse_args()
    try:
        traffic = workload(args.requests, args.seed)
    except ValueError as exc:
        parser.error(str(exc))
    profiles = [experiment(traffic, name) for name in PROFILES]
    report = {"source": "simulated", "seed": args.seed, "cities": list(CITIES), "services": list(KINDS),
              "peak_limit": 4, "profiles": profiles}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for row in profiles:
        print(f"{row['profile']} · {row['requests']} 请求 · 上游 {row['upstream']} · "
              f"结果 {row['statuses']} · 缓存 {row['cache_hits']} · P95 {row['p95_ms']} ms")
    print(f"{len(CITIES)} 个城市 · 报告 {args.output}")
    return int(any(row["statuses"].get("city_mismatch", 0) or row["peak_upstream"] > 4 for row in profiles))


if __name__ == "__main__":
    raise SystemExit(main())
