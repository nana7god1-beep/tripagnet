"""Single-process concurrency limits for public lookups and model turns."""

from collections import OrderedDict
from concurrent.futures import Future
from threading import BoundedSemaphore, Lock
from time import monotonic


class ProviderBusy(RuntimeError):
    pass


class SharedLookup:
    def __init__(self, max_inflight=4, max_entries=256, admit_timeout=.25, join_timeout=8):
        self._slots = BoundedSemaphore(max_inflight)
        self._lock = Lock()
        self._cache = OrderedDict()
        self._pending = {}
        self._metrics = dict(upstream=0, joined=0, cached=0, rejected=0, active=0, peak=0)
        self._max_entries = max_entries
        self._admit_timeout = admit_timeout
        self._join_timeout = join_timeout

    def stats(self):
        with self._lock:
            return self._metrics.copy()

    def get(self, key, ttl, fetch):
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
                return waiting.result(timeout=self._join_timeout)
            except TimeoutError:
                raise ProviderBusy("相同查询仍在处理，请稍后重试") from None

        admitted = self._slots.acquire(timeout=self._admit_timeout)
        try:
            if not admitted:
                with self._lock:
                    self._metrics["rejected"] += 1
                raise ProviderBusy("地图服务当前繁忙，请稍后重试")
            with self._lock:
                self._metrics["upstream"] += 1
                self._metrics["active"] += 1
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
                if admitted:
                    self._metrics["active"] -= 1
            if admitted:
                self._slots.release()


map_lookup = SharedLookup()
model_slots = BoundedSemaphore(4)
