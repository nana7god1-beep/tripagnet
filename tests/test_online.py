from datetime import date, timedelta

import pytest

from models import TripRequest
from replan import plan_trip
from tools import FixtureTools


def sample():
    request = TripRequest.demo(arrival="2026-12-07T08:00", departure="2026-12-07T22:00",
                               budget_fen=100000, hotel_name=None, hotel_locked=False, hotel_total_fen=None)
    return plan_trip(request, FixtureTools())


def test_online_smoke_reports_routes_without_claiming_adoptability_or_human_review():
    from eval.online import assess_journey

    plan = sample()
    plan.status = "partial"
    plan.pending = ["门票费用"]
    row = assess_journey("杭州", date(2026, 12, 7), plan)
    assert row["status"] == "partial" and row["route_status"] == "ok"
    assert row["adoptable"] is False and row["human_review"] == "not_reviewed"
    assert row["pending"] == ["门票费用"]


def test_online_smoke_verifies_return_buffer_before_counting_adoptable():
    from eval.online import assess_journey

    plan = sample()
    healthy = assess_journey("杭州", date(2026, 12, 7), plan)
    assert healthy["adoptable"] is True and healthy["human_review"] == "not_reviewed"
    plan.legs[-1].start = plan.request.departure - timedelta(minutes=15)
    invalid = assess_journey("杭州", date(2026, 12, 7), plan)
    assert invalid["status"] == "error" and invalid["code"] == "return_buffer"
    assert invalid["adoptable"] is False


@pytest.mark.parametrize(("extra_args", "exit_code"), [([], 0), (["--require-adoptable"], 1)])
def test_online_cli_only_requires_adoptability_in_strict_mode(monkeypatch, tmp_path, extra_args, exit_code):
    import sys

    from eval import online

    async def journeys(*_args):
        plan = sample()
        plan.status = "partial"
        plan.pending = ["门票费用"]
        return [online.assess_journey("杭州", date(2026, 12, 7), plan)]

    monkeypatch.setenv("AMAP_KEY", "test")
    monkeypatch.setattr(online, "model_provider", lambda: "test")
    monkeypatch.setattr(online, "smoke", lambda *_: [{"city": "杭州", "operation": "transit", "status": "ok"}])
    monkeypatch.setattr(online, "journeys", journeys)
    target = tmp_path / "report.json"
    monkeypatch.setattr(sys, "argv", ["online", "--with-agent", "--output", str(target), *extra_args])
    assert online.main() == exit_code
    assert target.is_file()
