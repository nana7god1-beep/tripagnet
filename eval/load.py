"""Local burst tests with a simulated map provider."""

from concurrent.futures import ThreadPoolExecutor
from math import ceil
from threading import Barrier, Lock
from time import perf_counter, sleep

from capacity import ProviderBusy, SharedLookup
from tools import ToolError


def burst(name, count, key_for, *, use_limit=True, cached=(), slow_key=None, rate_limited_key=None):
    lookup = SharedLookup(max_inflight=4, admit_timeout=.02)
    start_line = Barrier(count)
    lock = Lock()
    calls = active = peak = 0

    for key in cached:
        lookup.get(key, 30, lambda: {"duration_seconds": 600})
    started_metrics = lookup.stats()

    def provider(key):
        nonlocal calls, active, peak
        with lock:
            calls += 1
            active += 1
            peak = max(peak, active)
        try:
            sleep(.22 if key == slow_key else .08)
            if key == rate_limited_key:
                raise ToolError("rate_limited", "模拟上游限流")
            return {"duration_seconds": 600}
        finally:
            with lock:
                active -= 1

    def worker(index):
        start_line.wait(timeout=5)
        start = perf_counter()
        key = key_for(index)
        try:
            if use_limit:
                lookup.get(key, 30, lambda: provider(key))
            else:
                provider(key)
            status = "success"
        except ProviderBusy:
            status = "busy"
        except ToolError as exc:
            status = exc.code
        return status, (perf_counter() - start) * 1000

    with ThreadPoolExecutor(max_workers=count) as pool:
        results = list(pool.map(worker, range(count)))
    latencies = sorted(elapsed for status, elapsed in results if status == "success")
    metrics = lookup.stats()
    return {
        "场景": name, "请求": count, "成功": len(latencies), "上游": calls,
        "峰值": peak, "合并": metrics["joined"] - started_metrics["joined"],
        "缓存": metrics["cached"] - started_metrics["cached"],
        "忙": sum(status == "busy" for status, _ in results),
        "上游限流": sum(status == "rate_limited" for status, _ in results),
        "成功请求P95毫秒": round(latencies[ceil(len(latencies) * .95) - 1], 1) if latencies else None,
    }


def main():
    def mixed(index):
        return ("popular", "slow", "quota", "direct")[index % 4]

    for row in (
        burst("相同请求 · 每个直接调用", 32, lambda _: "same-route", use_limit=False),
        burst("相同请求 · 请求合并", 32, lambda _: "same-route"),
        burst("不同请求 · 并发限额", 32, lambda i: f"route-{i}"),
        burst("混合冷缓存 · 慢上游与限流", 32, mixed, slow_key="slow", rate_limited_key="quota"),
        burst("混合热缓存 · 慢上游与限流", 32, mixed, cached=("popular",), slow_key="slow",
              rate_limited_key="quota"),
    ):
        print(" | ".join(f"{key} {value}" for key, value in row.items()))


if __name__ == "__main__":
    main()
