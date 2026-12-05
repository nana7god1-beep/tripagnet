from datetime import date, datetime, time

from models import Hours, TripRequest
from replan import change_request
from tools import AmapTools, FixtureTools


def test_amap_duration_is_rounded_up_and_missing_fare_is_preserved(monkeypatch):
    source = FixtureTools()
    origin = source.places["east"].model_copy(update={"longitude": 120.3, "latitude": 30.2})
    dest = source.places["lakeside"].model_copy(update={"longitude": 120.1, "latitude": 30.2})
    tools = AmapTools("test")
    observed = {}

    def stub(path, **params):
        observed.update(params, path=path)
        return {"route": {"transits": [{"cost": {"duration": "121"},
                                        "walking_distance": "123", "segments": []}]}}

    monkeypatch.setattr(tools, "_request", stub)
    leg = tools.get_route(origin, dest, datetime(2026, 12, 7, 13), "transit")
    assert (leg.duration_min, leg.walking_m, leg.fare_fen) == (3, 123, None)
    assert observed["date"] == "2026-12-07"


def test_quote_expires_after_date_or_party_change():
    req = TripRequest.demo()
    assert change_request(req, {"arrival": "2026-12-07T14:00"}).hotel_total_fen == 72000
    assert change_request(req, {"arrival": "2026-12-08T14:00"}).hotel_total_fen is None
    assert change_request(req, {"travelers": 3}).hotel_total_fen is None


def test_confirmed_holiday_override_wins_over_weekly_closure():
    museum = FixtureTools().rules["杭州西湖博物馆·西博馆区"]
    tuesday = date(2026, 12, 8)
    assert museum.on(tuesday) is None
    override = Hours(opens=time(9), last_entry=time(16), closes=time(17))
    rule = museum.model_copy(update={"exceptions": {tuesday: override}})
    assert rule.on(tuesday) == override


def test_amap_v5_transit_segments_supply_walking_and_fare(monkeypatch):
    tools = AmapTools("test")
    loc = {"longitude": 120.3, "latitude": 30.2}
    source = FixtureTools()
    origin = source.places["east"].model_copy(update=loc)
    dest = source.places["lakeside"].model_copy(update=loc)

    def stub(path, **params):
        assert params["city1"] == params["city2"] == "0571"
        assert params["time"] == "13-05"
        assert params["strategy"] == "3"
        return {"route": {"transits": [
            {"cost": {"duration": "3660"}, "segments": [
                {"walking": {"distance": "350"}, "bus": {"buslines": [{"name": "地铁 1 号线"}]},
                 "cost": {"transit_fee": "3.00"}},
                {"walking": {"distance": "50"}},
            ]},
        ]}}

    monkeypatch.setattr(tools, "_request", stub)
    leg = tools.get_route(origin, dest, datetime(2026, 12, 7, 13, 5), "transit", less_walking=True)
    assert (leg.duration_min, leg.walking_m, leg.fare_fen) == (61, 400, 300)
