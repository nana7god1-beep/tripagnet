from datetime import datetime
from pathlib import Path

from models import TripRequest
from tools import FixtureTools
from replan import plan_trip
from session import PlanStore


def test_late_train_moves_museum_and_keeps_hotel(tmp_path):
    tools = FixtureTools()
    request = TripRequest.demo()
    original = plan_trip(request, tools)
    assert original.status == "ready"
    assert original.visits[0].start.isoformat() == "2026-12-07T14:35:00"
    tools.trace.clear()
    changed = request.model_copy(update={"arrival": datetime(2026, 12, 7, 16, 40)})
    updated = plan_trip(changed, tools, previous=original)
    assert updated.status == "ready"
    assert updated.hotel.id == original.hotel.id
    assert updated.visits[0].start.date().isoformat() == "2026-12-09"
    assert "last_entry" in {x.code for x in updated.conflicts}
    assert "closed" in {x.code for x in updated.conflicts}
    assert not {"get_stay_quote", "get_visit_rules", "search_places"} & {x.tool for x in tools.trace}
    store = PlanStore(tmp_path)
    store.save("demo", original)
    store.save("demo", updated)
    assert store.latest("demo") == updated


def test_missing_quote_makes_budget_unverified():
    request = TripRequest.demo(hotel_total_fen=None)
    result = plan_trip(request, FixtureTools())
    assert result.status == "partial"
    assert result.known_fen == 2000
    assert "住宿报价" in result.pending


def test_unreachable_return_reports_conflict():
    request = TripRequest.demo(
        arrival=datetime(2026, 12, 7, 16, 40), departure=datetime(2026, 12, 9, 9, 30),
    )
    result = plan_trip(request, FixtureTools())
    assert result.status == "infeasible"
    assert "return_buffer" in {x.code for x in result.conflicts}
