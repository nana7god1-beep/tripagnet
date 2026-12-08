from datetime import date, datetime, time

import pytest

from models import Hours, TripRequest
from replan import change_request, plan_trip
from tools import AmapTools, FixtureTools


WEST_LAKE_CLOSURE = "https://www.hzzx.gov.cn/cshz/content/2025-09/24/content_9090025.htm"
TYPHOON_CLOSURE = "https://hznews.hangzhou.com.cn/chengshi/content/2026-08/28/content_9291623.htm"
TYPHOON_REOPENING = "https://hznews.hangzhou.com.cn/chengshi/content/2026-08/28/content_9292490.htm"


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


def museum_day(day):
    return TripRequest.demo(arrival=datetime.combine(day, time(8)), departure=datetime.combine(day, time(22)),
                            hotel_name=None, hotel_locked=False, hotel_total_fen=None)


@pytest.mark.parametrize("day", (date(2026, 10, 6), date(2027, 10, 5)))
def test_public_holiday_opens_regular_tuesday_with_calendar_evidence(day):
    request = museum_day(day)
    result = plan_trip(request, FixtureTools())
    assert result.status == "ready"
    assert result.visits[0].day == day
    assert result.visits[0].calendar_evidence.status == "official"


def test_uncovered_holiday_year_is_unknown_instead_of_confirmed_closed():
    result = plan_trip(museum_day(date(2028, 10, 3)), FixtureTools())
    assert result.status == "partial"
    assert {issue.code for issue in result.conflicts} == {"holiday_unverified"}
    assert not result.visits and not result.legs


def test_dated_confirmation_applies_only_to_checked_date_and_keeps_its_evidence():
    request = museum_day(date(2026, 10, 6))
    name = request.attractions[0]
    day = request.arrival.date()
    row = {"hours": {"opens": "10:00", "last_entry": "16:00", "closes": "17:00"},
           "admission_fen": 1500, "reservation": "not_required", "reference": "核验记录 A",
           "checked_at": "2026-10-05T17:30:00+08:00"}

    def run(check_day, check):
        updated = change_request(request, {"venue_checks": {name: {check_day: check}}})
        tools = FixtureTools()
        tools.scenario = "online"
        return plan_trip(updated, tools)

    missing = run(date(2026, 10, 5), row)
    assert missing.status == "partial"
    checked = run(day, row)
    assert checked.status == "ready"
    assert checked.visits[0].start.time() == time(10)
    assert checked.visits[0].day_evidence.reference == "核验记录 A"
    assert checked.known_fen == missing.known_fen + 3000
    closed = run(day, {**row, "hours": None})
    assert closed.status == "infeasible"
    assert closed.conflicts[0].code == "temporary_closure"


@pytest.mark.parametrize(("day", "notice"), [(date(2025, 9, 26), WEST_LAKE_CLOSURE),
                                            (date(2026, 8, 28), TYPHOON_CLOSURE)])
def test_verified_closure_survives_switch_to_catalogued_alias(monkeypatch, day, notice):
    request = museum_day(day)
    name = request.attractions[0]
    alias = "杭州西湖博物馆总馆"
    tools = AmapTools("local-test")

    def provider(path, **params):
        assert path == "place/text", "已核验闭馆时无需查询路段"
        if params["keywords"] == alias:
            return {"pois": [{"id": "museum", "location": "120.1,30.2", "name": alias, "address": "南山路89号"}]}
        return {"pois": [{"id": "east", "location": "120.2,30.3", "name": "杭州东站", "address": "天城路"}]}

    monkeypatch.setattr(tools, "_request", provider)
    closed = {"hours": None, "reference": notice, "checked_at": "2026-12-06T12:00:00+08:00"}
    request = change_request(request, {"attractions": [alias], "venue_checks": {name: {day: closed}}})
    plan = plan_trip(request, tools)
    assert plan.status == "infeasible" and not plan.legs
    assert plan.conflicts[0].evidence.reference == notice


def test_reopening_selects_next_day_without_changing_hotel():
    request = TripRequest.demo(arrival="2026-08-28T08:00", departure="2026-08-29T21:00")
    name = request.attractions[0]
    rule = FixtureTools().rules[name]
    checks = {name: {
        "2026-08-28": {"hours": None, "reference": TYPHOON_CLOSURE, "checked_at": "2026-12-06T12:00:00+08:00"},
        "2026-08-29": {"hours": rule.hours.model_dump(), "reference": TYPHOON_REOPENING,
                       "checked_at": "2026-12-06T12:00:00+08:00"},
    }}
    tools = FixtureTools()
    original = plan_trip(request, tools)
    plan = plan_trip(change_request(request, {"venue_checks": checks}), tools, original)
    assert plan.status == "ready"
    assert original.visits[0].start.date() == date(2026, 8, 28)
    assert plan.visits[0].start.date() == date(2026, 8, 29)
    assert plan.visits[0].day_evidence.reference == TYPHOON_REOPENING
    assert plan.hotel == original.hotel


def test_newer_date_verification_for_same_identity_wins():
    request = museum_day(date(2026, 8, 29))
    name = request.attractions[0]
    tools = FixtureTools()
    pending = {"hours": None, "reference": TYPHOON_CLOSURE, "checked_at": "2026-08-28T11:00:00+08:00"}
    reopened = {"hours": tools.rules[name].hours.model_dump(), "reference": TYPHOON_REOPENING,
                "checked_at": "2026-08-28T23:55:00+08:00"}
    checks = {name: {"2026-08-29": pending}, "杭州西湖博物馆总馆": {"2026-08-29": reopened}}
    plan = plan_trip(change_request(request, {"venue_checks": checks}), tools)
    assert plan.status == "ready"
    assert plan.visits[0].day_evidence.reference == TYPHOON_REOPENING


@pytest.mark.parametrize("hours", [None, {"opens": "09:00", "last_entry": "16:30", "closes": "17:00"}])
def test_expired_dated_evidence_requires_recheck_before_any_route(hours, monkeypatch):
    import replan

    monkeypatch.setattr(replan, "now", lambda: datetime.fromisoformat("2026-12-06T12:00:00+08:00"))
    request = museum_day(date(2026, 12, 7))
    record = {"hours": hours, "reference": "测试核验记录", "checked_at": "2026-12-04T12:00:00+08:00",
              "valid_until": "2026-12-05T12:00:00+08:00"}
    request = change_request(request, {"venue_checks": {request.attractions[0]: {"2026-12-07": record}}})
    tools = FixtureTools()
    plan = plan_trip(request, tools)
    assert plan.status == "partial" and not plan.visits and not plan.legs
    assert plan.conflicts[0].code == "venue_check_expired"
    assert plan.conflicts[0].evidence.reference == record["reference"]
    assert not any(event.tool == "get_route" for event in tools.trace)


def test_verified_later_date_outranks_earlier_date_with_missing_facts():
    request = TripRequest.demo()
    name = request.attractions[0]
    verified_day = request.departure.date()
    updated = change_request(request, {"venue_checks": {name: {verified_day: {
        "hours": {"opens": "09:00", "last_entry": "16:30", "closes": "17:00"},
        "admission_fen": 0, "reservation": "not_required", "reference": "已核对当日安排",
        "checked_at": "2026-12-04T13:20:00+08:00",
    }}}})
    tools = FixtureTools()
    original = plan_trip(request, tools)
    tools.scenario = "online"
    tools.begin_turn()
    result = plan_trip(updated, tools, original, reference=original)
    assert original.visits[0].day == request.arrival.date()
    assert result.status == "ready" and result.visits[0].day == verified_day


def test_published_general_admission_resolves_only_price_and_carries_its_own_source(monkeypatch):
    import replan

    monkeypatch.setattr(replan, "now", lambda: datetime.fromisoformat("2026-12-06T20:00:00+08:00"))
    tools = FixtureTools()
    tools.scenario = "online"
    request = museum_day(date(2026, 12, 7))
    name = request.attractions[0]
    tools.rules[name].admission_fen = None
    result = plan_trip(request, tools)
    visit = result.visits[0]
    assert result.status == "partial"
    assert result.pending == [f"{name} 开放例外及预约状态"]
    assert visit.admission_fen == 0
    assert visit.admission_evidence.reference == "https://www.ezhejiang.gov.cn/2021-06/17/c_633590.htm"
    assert visit.admission_evidence.reference != visit.rule.evidence.reference

    monkeypatch.setattr(replan, "now", lambda: datetime.fromisoformat("2027-01-07T08:00:00+08:00"))
    result = plan_trip(museum_day(date(2027, 1, 7)), tools)
    assert f"{name} 门票费用" in result.pending
    assert result.visits[0].admission_evidence is None


def test_archived_closure_record_is_bounded_and_needs_no_session_override():
    tools = FixtureTools()
    tools.scenario = "online"
    closed = plan_trip(museum_day(date(2025, 9, 26)), tools)
    assert closed.status == "infeasible" and not closed.legs
    assert closed.conflicts[0].evidence.reference == WEST_LAKE_CLOSURE
    tools.begin_turn()
    reopened = plan_trip(museum_day(date(2025, 10, 1)), tools)
    assert reopened.visits[0].day == date(2025, 10, 1)


def test_manual_dated_admission_takes_precedence_over_general_admission(monkeypatch):
    import replan

    monkeypatch.setattr(replan, "now", lambda: datetime.fromisoformat("2026-12-06T20:00:00+08:00"))
    tools = FixtureTools()
    tools.scenario = "online"
    request = museum_day(date(2026, 12, 7))
    name = request.attractions[0]
    check = {"hours": tools.rules[name].hours.model_dump(), "admission_fen": 1500,
             "reservation": "not_required", "reference": "当日人工核验", "checked_at": "2026-12-06T19:00:00+08:00"}
    plan = plan_trip(change_request(request, {"venue_checks": {name: {"2026-12-07": check}}}), tools)
    assert plan.status == "ready"
    assert plan.visits[0].admission_fen == 1500
    assert plan.visits[0].admission_evidence.reference == check["reference"]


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


def test_curated_museum_resolves_verified_venue_instead_of_exhibit_or_parking(monkeypatch):
    from replan import resolve_place

    cases = [
        ("杭州", "杭州西湖博物馆西博馆区", [
            {"id": "museum", "location": "120.1,30.2", "name": "杭州西湖博物馆总馆", "address": "南山路89号"},
            {"id": "parking", "location": "120.2,30.2", "name": "西湖博物馆停车场", "address": "南山路89号"},
        ]),
        ("上海", "上海博物馆东馆", [
            {"id": "museum", "location": "121.1,31.2", "name": "上海博物馆(东馆)", "address": "世纪大道1952号(近地铁站)"},
            {"id": "exhibit", "location": "121.2,31.2", "name": "上海博物馆东馆青铜馆", "address": "世纪大道1862号"},
            {"id": "parking", "location": "121.3,31.2", "name": "上海博物馆东馆停车场", "address": "世纪大道1952号"},
        ]),
    ]
    for city, name, response in cases:
        tools = AmapTools("local-test", city)

        def provider(path, **params):
            assert "types" not in params
            return {"pois": response}

        monkeypatch.setattr(tools, "_request", provider)
        place = resolve_place(tools, "attraction", name)
        assert place.id == "museum"
        assert tools.get_visit_rules(place).evidence.status == "official"
