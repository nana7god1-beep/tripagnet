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
    attempts = []

    def timeout(*args, **kwargs):
        attempts.append("timeout")
        raise TimeoutError

    def quota(url, **kwargs):
        attempts.append("quota")
        raise HTTPError(url, 429, "limit", None, None)

    monkeypatch.setattr("tools.urlopen", timeout)
    tools = AmapTools("unit-test")
    with pytest.raises(ToolError, match="超时"):
        tools._request("direction/walking", test="transient")
    assert attempts == ["timeout", "timeout"]
    monkeypatch.setattr("tools.urlopen", quota)
    tools = AmapTools("unit-test")
    with pytest.raises(ToolError, match="限流"):
        tools._request("direction/walking", test="quota")
    assert attempts == ["timeout", "timeout", "quota"]


def test_amap_quota_response_protects_other_queries_this_turn(monkeypatch):
    from io import BytesIO

    attempts = []

    def provider(*args, **kwargs):
        attempts.append(1)
        return BytesIO(b'{"status":"0","infocode":"10020"}')

    monkeypatch.setattr("tools.urlopen", provider)
    tools = AmapTools("quota-test")
    for path in ("place/text", "direction/transit/integrated"):
        with pytest.raises(ToolError, match="10020") as result:
            tools._request(path, test="quota")
        assert result.value.code == "rate_limited"
    assert len(attempts) == 1
    tools.begin_turn()
    with pytest.raises(ToolError, match="10020"):
        tools._request("place/text", test="quota")
    assert len(attempts) == 2


def test_place_matching_tolerates_punctuation_in_user_supplied_name():
    from replan import resolve_place

    tools = FixtureTools()
    result = resolve_place(tools, "attraction", "杭州西湖博物馆 西博馆区")
    assert result.id == "museum"


def test_amap_distinguishes_tls_failure_from_timeout(monkeypatch):
    from ssl import SSLEOFError
    from urllib.error import URLError

    def proxy_failure(*args, **kwargs):
        raise URLError(SSLEOFError(8, "test TLS EOF"))

    monkeypatch.setattr("tools.urlopen", proxy_failure)
    with pytest.raises(ToolError) as result:
        AmapTools("local-test")._request("weather/weatherInfo", city="330100")
    assert result.value.code == "tls"


def test_amap_direct_transport_is_explicit_and_uses_https(monkeypatch):
    from io import BytesIO

    captured = []

    class Opener:
        def open(self, url, timeout):
            captured.append(url)
            return BytesIO(b'{"status":"1"}')

    def create(handler):
        assert handler.proxies == {}
        return Opener()

    monkeypatch.setenv("AMAP_NETWORK", "direct")
    monkeypatch.setattr("tools.build_opener", create)
    assert AmapTools("local-test")._request("weather/weatherInfo", api_version="v3")["status"] == "1"
    assert captured[0].startswith("https://restapi.amap.com/v3/")


def test_confirmed_hotel_address_resolves_branch_and_invalidates_old_quote():
    from eval.dialogue import DialogueTools
    from replan import change_request

    tools = DialogueTools("杭州", "ambiguous_hotel")
    first = TripRequest.demo(hotel_name="湖滨酒店", hotel_address="西湖商圈")
    plan = plan_trip(first, tools)
    assert plan.hotel.id == "lakeside"
    updated = change_request(first, {"hotel_address": "东站商圈", "hotel_locked": False})
    assert updated.hotel_total_fen is None
    changed = plan_trip(updated, tools, plan)
    assert changed.hotel.id == "station"
    assert "住宿报价" in changed.pending


def test_map_overload_preserves_open_days_without_inventing_route_or_arrival(monkeypatch):
    from datetime import date

    tools = FixtureTools()

    def busy(*args):
        raise ToolError("busy", "模拟上游拥堵")

    monkeypatch.setattr(tools, "_route", busy)
    result = plan_trip(TripRequest.demo(), tools)
    assert result.status == "partial"
    assert not result.visits and not result.legs
    assert result.prechecked_stops[0].allowed_days == [date(2026, 12, 7), date(2026, 12, 9)]
    assert result.prechecked_stops[0].evidence.status == "official"
    assert any("返程" in note for note in result.pending)


def test_known_closure_is_detected_before_any_transport_provider_call():
    request = TripRequest.demo(visit_appointments={"杭州西湖博物馆·西博馆区": "2026-12-08T14:00"})
    tools = FixtureTools()
    result = plan_trip(request, tools)
    assert result.status == "infeasible"
    assert {issue.code for issue in result.conflicts} == {"closed"}
    assert not any(event.tool == "get_route" for event in tools.trace)
