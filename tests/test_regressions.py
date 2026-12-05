from datetime import datetime
from urllib.error import HTTPError

import pytest

from models import TripRequest
from replan import plan_trip
from tools import AmapTools, FixtureTools, ToolError


@pytest.mark.parametrize("city", ("杭州", "上海"))
def test_day_trip_only_contains_actual_waypoints(city):
    request = TripRequest.demo(city=city, departure=datetime(2026, 12, 7, 21),
                              hotel_name=None, hotel_locked=False, hotel_total_fen=None)
    tools = FixtureTools(city)
    plan = plan_trip(request, tools)
    assert plan.status == "ready"
    assert plan.hotel is plan.quote is None
    assert [leg.origin.name for leg in plan.legs] == [request.station_in, request.attractions[0]]
    assert plan.legs[-1].destination.name == request.station_out
    assert not any(event.tool == "get_stay_quote" for event in tools.trace)


@pytest.mark.parametrize("code", ("no_route", "timeout"))
def test_same_query_failure_is_reused_within_turn_but_retryable_next_turn(monkeypatch, code):
    tools = FixtureTools()
    requests = []
    original = tools._route

    def route(origin, dest, departure, mode, less_walking):
        requests.append((origin.id, dest.id, departure, mode, less_walking))
        raise ToolError(code, "Injected map failure")

    monkeypatch.setattr(tools, "_route", route)
    request = TripRequest.demo()
    plan = plan_trip(request, tools)
    assert len(requests) == 1
    assert plan.status == "partial"
    assert any(issue.code == code for issue in plan.conflicts)
    tools.begin_turn()
    monkeypatch.setattr(tools, "_route", original)
    assert plan_trip(request, tools).status == "ready"


def test_map_retries_transient_failure_only(monkeypatch):
    tools = AmapTools("unit-test")
    attempts = []

    def timeout(*args, **kwargs):
        attempts.append("timeout")
        raise TimeoutError

    def quota(url, **kwargs):
        attempts.append("quota")
        raise HTTPError(url, 429, "limit", None, None)

    monkeypatch.setattr("tools.urlopen", timeout)
    with pytest.raises(ToolError, match="超时"):
        tools._request("direction/walking", test="transient")
    assert attempts == ["timeout", "timeout"]
    monkeypatch.setattr("tools.urlopen", quota)
    with pytest.raises(ToolError, match="限流"):
        tools._request("direction/walking", test="quota")
    assert attempts == ["timeout", "timeout", "quota"]


def test_amap_quota_response_protects_other_queries_this_turn(monkeypatch):
    from io import BytesIO

    tools = AmapTools("quota-test")
    attempts = []

    def provider(*args, **kwargs):
        attempts.append(1)
        return BytesIO(b'{"status":"0","infocode":"10020"}')

    monkeypatch.setattr("tools.urlopen", provider)
    for path in ("place/text", "direction/transit/integrated"):
        with pytest.raises(ToolError, match="10020") as result:
            tools._request(path, test="quota")
        assert result.value.code == "rate_limited"
    assert len(attempts) == 1
    tools.begin_turn()
    with pytest.raises(ToolError, match="10020"):
        tools._request("place/text", test="quota")
    assert len(attempts) == 2
