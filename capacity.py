"""Single-process concurrency limits for public lookups and model turns."""

from collections import OrderedDict
from concurrent.futures import Future
from functools import lru_cache
from math import isfinite
from threading import BoundedSemaphore, Lock
from time import monotonic, sleep


class ProviderBusy(RuntimeError):
    pass


class RequestRate:
    """Pace physical sends independently of the in-flight request semaphore."""

    def __init__(self, per_second):
        if not isfinite(per_second) or per_second <= 0:
            raise ValueError("AMAP_QPS 必须为正数")
        self._interval = 1 / per_second
        self._lock = Lock()
        self._next = 0.0

    def acquire(self, *, deadline):
        with self._lock:
            now = monotonic()
            start = max(now, self._next)
            if start >= deadline:
                raise ProviderBusy("地图每秒请求预算已用完，请稍后重试")
            self._next = start + self._interval
        if start > now:
            sleep(start - now)


@lru_cache(maxsize=32)
def provider_rate(account, per_second):
    return RequestRate(per_second)


class SharedLookup:
    def __init__(self, max_inflight=4, max_entries=256, admit_timeout=.25, join_timeout=8,
                 background_inflight=None):
        self._slots = BoundedSemaphore(max_inflight)
        self._background = BoundedSemaphore(background_inflight) if background_inflight else None
        self._lock = Lock()
        self._cache = OrderedDict()
        self._pending = {}
        self._metrics = dict(upstream=0, joined=0, cached=0, rejected=0, background_rejected=0, active=0, peak=0)
        self._max_entries = max_entries
        self._admit_timeout = admit_timeout
        self._join_timeout = join_timeout

    def stats(self):
        with self._lock:
            return self._metrics.copy()

    def get(self, key, ttl, fetch, *, deadline=None, background=False):
        def available(maximum):
            return maximum if deadline is None else max(0, min(maximum, deadline - monotonic()))

        if deadline is not None and deadline <= monotonic():
            raise ProviderBusy("地图等待预算已到期")
        with self._lock:
            if key in self._cache:
                until, value = self._cache[key]
                if until > monotonic():
                    self._cache.move_to_end(key)
                    self._metrics["cached"] += 1
                    return value
                del self._cache[key]
            waiting = self._pending.get(key)
            if waiting is not None:
                self._metrics["joined"] += 1
            else:
                current = Future()
                self._pending[key] = current

        if waiting is not None:
            try:
                return waiting.result(timeout=available(self._join_timeout))
            except TimeoutError:
                raise ProviderBusy("相同查询仍在处理，请稍后重试") from None

        admit_until = monotonic() + available(self._admit_timeout)
        bg = self._background if background else None
        admitted_background = admitted = started = False
        try:
            if bg is not None:
                admitted_background = bg.acquire(timeout=max(0, admit_until - monotonic()))
                if not admitted_background:
                    with self._lock:
                        self._metrics["rejected"] += 1
                        self._metrics["background_rejected"] += 1
                    raise ProviderBusy("可延后的地图查询当前繁忙")
            admitted = self._slots.acquire(timeout=max(0, admit_until - monotonic()))
            if not admitted or (deadline is not None and deadline <= monotonic()):
                with self._lock:
                    self._metrics["rejected"] += 1
                raise ProviderBusy("地图服务当前繁忙，请稍后重试")
            with self._lock:
                self._metrics["upstream"] += 1
                self._metrics["active"] += 1
                started = True
                self._metrics["peak"] = max(self._metrics["peak"], self._metrics["active"])
            value = fetch()
            with self._lock:
                self._cache[key] = (monotonic() + ttl, value)
                if len(self._cache) > self._max_entries:
                    self._cache.popitem(last=False)
            current.set_result(value)
            return value
        except BaseException as exc:
            current.set_exception(exc)
            raise
        finally:
            with self._lock:
                del self._pending[key]
                if started:
                    self._metrics["active"] -= 1
            if admitted:
                self._slots.release()
            if admitted_background:
                bg.release()


map_lookup = SharedLookup(background_inflight=2)
model_slots = BoundedSemaphore(4)
