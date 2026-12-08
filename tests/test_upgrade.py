from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
from threading import Barrier, Lock
from time import sleep

import pytest

from models import TripRequest
from replan import plan_trip
from session import PlanStore
from tools import FixtureTools


def test_shanghai_reuses_same_planner_with_separate_rules():
    request = TripRequest.demo(city="上海", station_in="上海虹桥站", station_out="上海虹桥站",
                              hotel_name="浦东世纪大道酒店（演示）", attractions=["上海博物馆东馆"])
    plan = plan_trip(request, FixtureTools("上海"))
    assert plan.status == "ready"
    assert plan.visits[0].place.name == "上海博物馆东馆"
    assert plan.visits[0].rule.hours.last_entry.hour == 17


def test_appointment_and_closure_preserve_explicit_constraints():
    name = "杭州西湖博物馆·西博馆区"
    request = TripRequest.demo(visit_appointments={name: datetime(2026, 12, 7, 15)})
    original = plan_trip(request, FixtureTools())
    assert original.visits[0].start.hour == 15
    changed = request.model_copy(update={"closures": {name: [date(2026, 12, 7)]}})
    result = plan_trip(changed, FixtureTools(), original)
    assert result.status == "infeasible"
    assert "temporary_closure" in {issue.code for issue in result.conflicts}


def test_duplicate_public_queries_share_one_provider_call():
    from capacity import SharedLookup

    workers = 12
    ready = Barrier(workers)
    lock = Lock()
    actual = 0
    lookup = SharedLookup(max_inflight=2)

    def fetch():
        nonlocal actual
        with lock:
            actual += 1
        sleep(.06)
        return {"duration": 320}

    def query(_):
        ready.wait(timeout=3)
        return lookup.get("same-route", 30, fetch)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(query, range(workers)))
    assert actual == 1
    assert results == [{"duration": 320}] * workers
    assert lookup.stats()["joined"] + lookup.stats()["cached"] == workers - 1


def test_stale_plan_cannot_overwrite_newer_plan(tmp_path):
    from session import VersionConflict

    store = PlanStore(tmp_path)
    plan = plan_trip(TripRequest.demo(), FixtureTools())
    store.save("demo", plan)
    with pytest.raises(VersionConflict):
        store.save("demo", plan)
    assert store.latest("demo") == plan


def test_draft_survives_refresh_and_keeps_confirmed_fields(tmp_path):
    from context import Conversation

    store = PlanStore(tmp_path)
    state = Conversation().remember({"budget_fen": 200000, "travelers": 3})
    store.commit_turn("demo", 0, 0, state.record("三人，预算两千", "哪天出发？"))
    loaded = PlanStore(tmp_path).conversation("demo")
    assert loaded.draft == {"budget_fen": 200000, "travelers": 3}
    assert loaded.recent[-1].answer == "哪天出发？"


def test_agent_recovers_draft_and_finishes_after_restart(tmp_path):
    import asyncio

    from agent import run_agent
    from demo import ReplayModel

    store = PlanStore(tmp_path)
    tools = FixtureTools()
    first = asyncio.run(run_agent("三人，预算两千", tools,
                                  model=ReplayModel({"budget_fen": 200000, "travelers": 3})))
    assert first.plan is None
    store.commit_turn("session", 0, 0, first.conversation)
    loaded = PlanStore(tmp_path).conversation("session")
    remainder = TripRequest.demo().model_dump(mode="json", exclude={"venue_checks"})
    del remainder["budget_fen"], remainder["travelers"]
    second = asyncio.run(run_agent("时间和景点已确认", tools,
                                   model=ReplayModel(remainder), conversation=loaded))
    assert second.plan.request.travelers == 3
    assert second.plan.request.budget_fen == 200000
    assert second.conversation.draft == {}
    store.commit_turn("session", loaded.revision, 0, second.conversation, second.plan)
    with pytest.raises(Exception, match="已更新"):
        store.commit_turn("session", loaded.revision, 0, second.conversation)


def test_distinct_requests_respect_limit_and_overload_degrades():
    from capacity import ProviderBusy, SharedLookup

    lookup = SharedLookup(max_inflight=2, admit_timeout=.01)
    barrier = Barrier(10)

    def query(number):
        barrier.wait(timeout=3)
        try:
            return lookup.get(number, 10, lambda: sleep(.08) or True)
        except ProviderBusy:
            return False

    with ThreadPoolExecutor(max_workers=10) as pool:
        outcomes = list(pool.map(query, range(10)))
    assert sum(outcomes) == 2
    assert lookup.stats()["peak"] == 2
    assert lookup.stats()["rejected"] == 8
    assert lookup.get("retry", 10, lambda: "recovered") == "recovered"


def test_early_train_uses_an_early_hotel_departure():
    request = TripRequest.demo(departure=datetime(2026, 12, 9, 8))
    plan = plan_trip(request, FixtureTools())
    assert plan.status == "ready"
    assert plan.legs[-1].end <= datetime(2026, 12, 9, 7, 15)


def test_weather_uses_city_and_keeps_forecast_date_limit(monkeypatch):
    from tools import AmapTools, ToolError

    tools = AmapTools("test-key", "上海")

    def provider(path, **params):
        assert (path, params["city"], params["api_version"]) == ("weather/weatherInfo", "310000", "v3")
        return {"forecasts": [{"reporttime": "2026-12-05 08:00:00",
                               "casts": [{"date": "2026-12-06", "dayweather": "小雨",
                                          "daytemp": "14", "nighttemp": "8"}]}]}

    monkeypatch.setattr(tools, "_request", provider)
    forecast = tools.get_weather(date(2026, 12, 6), date(2026, 12, 7))
    assert [day.condition for day in forecast] == ["小雨"]
    assert forecast[0].day == date(2026, 12, 6)
    with pytest.raises(ToolError, match="预报范围"):
        tools.get_weather(date(2026, 12, 9), date(2026, 12, 10))


def test_rate_budget_is_independent_from_inflight_limit(monkeypatch):
    from capacity import ProviderBusy, RequestRate

    clock = [100.0]
    monkeypatch.setattr("capacity.monotonic", lambda: clock[0])
    monkeypatch.setattr("capacity.sleep", lambda duration: clock.__setitem__(0, clock[0] + duration))
    rate = RequestRate(5)
    rate.acquire(deadline=100.1)
    with pytest.raises(ProviderBusy):
        rate.acquire(deadline=100.1)
    rate.acquire(deadline=100.3)
    assert 100.19 <= clock[0] <= 100.21


def test_expired_lookup_budget_does_not_call_upstream():
    from time import monotonic

    from capacity import ProviderBusy, SharedLookup

    lookup = SharedLookup()
    with pytest.raises(ProviderBusy):
        lookup.get("deadline", 30, lambda: pytest.fail("must not call upstream"), deadline=monotonic()-1)
    assert lookup.stats()["upstream"] == 0


def test_background_lookups_cannot_take_all_inflight_slots():
    from threading import Event

    from capacity import ProviderBusy, SharedLookup

    lookup = SharedLookup(max_inflight=2, background_inflight=1, admit_timeout=.025)
    entered, release = Event(), Event()

    def slow():
        entered.set()
        assert release.wait(1)
        return "done"

    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = pool.submit(lambda: lookup.get("background-1", 10, slow, background=True))
        try:
            assert entered.wait(1)
            with pytest.raises(ProviderBusy):
                lookup.get("background-2", 10, lambda: "failed cap", background=True)
            assert lookup.get("essential route", 10, lambda: "verified") == "verified"
        finally:
            release.set()
        assert pending.result() == "done"
    assert lookup.stats()["background_rejected"] == 1


def test_structured_hotel_choices_are_bounded_and_expire():
    from context import Conversation

    choices = [{"name": "湖滨酒店", "address": f"分店{i}"} for i in range(9)]
    state = Conversation().offer_hotels(choices).committed()
    loaded = Conversation.model_validate_json(state.model_dump_json())
    assert len(loaded.model_context(include_candidates=True)["待确认的酒店候选"]) == 5
    assert "待确认的酒店候选" not in loaded.committed().committed().model_context(include_candidates=True)
