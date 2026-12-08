from datetime import datetime

import pytest

from context import Conversation
from models import TripRequest
from observability import TraceStep, TurnTrace
from replan import change_request, plan_trip
from session import PlanStore
from tools import FixtureTools


def test_trial_record_recovers_versions_dates_evidence_and_confirmations(tmp_path):
    from trial_record import build_record, render_markdown

    store = PlanStore(tmp_path)
    tools = FixtureTools()
    first = plan_trip(TripRequest.demo(), tools)
    state = store.commit_turn("trial", 0, 0, Conversation().record("私人聊天文本", "已核算"), first,
                              source="demo_initial")
    state = store.adopt("trial", first.version, state.revision)

    name = first.request.attractions[0]
    day = first.visits[0].day
    checked = change_request(first.request, {"venue_checks": {name: {day: {
        "hours": None, "reference": "已核验的临时闭馆公告", "checked_at": "2026-12-05T12:00:00+08:00",
    }}}})
    locked = change_request(checked, {"visit_appointments": {name: first.visits[0].start}})
    second = plan_trip(locked, tools, first, reference=first)
    state = store.commit_turn("trial", state.revision, first.version, state, second, source="venue_check")

    third = plan_trip(change_request(checked, {"arrival": "2026-12-07T16:40"}), tools, second, reference=first)
    trace = TurnTrace(base_version=2, result_version=3, model="test-model", status="completed",
                      steps=[TraceStep(kind="tool", name="build_itinerary", arguments={"raw": "不导出工具参数"})])
    state = store.commit_turn("trial", state.revision, second.version, state, third, source="agent", report=trace)
    state = store.adopt("trial", third.version, state.revision)
    store.adopt("trial", third.version, state.revision)
    store.save_trace("trial", TurnTrace(result_version=3, model="stale-model", commit_status="stale"))

    record = build_record(PlanStore(tmp_path), "trial")
    assert (record.initial_version, record.latest_version, record.adopted_version) == (1, 3, 3)
    assert [item.version for item in record.adoptions] == [1, 3]
    assert all(isinstance(item.adopted_at, datetime) for item in record.adoptions)
    assert record.versions[1].plan.status == "infeasible"
    assert record.versions[2].changes["arrival"].after == "2026-12-07T16:40:00"
    assert record.versions[2].agent_trace.model == "test-model"
    assert record.versions[2].agent_trace.calls[0].name == "build_itinerary"
    for output in (record.model_dump_json(), render_markdown(record)):
        assert "已核验的临时闭馆公告" in output
        assert "2026-12-09" in output
        assert "私人聊天文本" not in output and "不导出工具参数" not in output


def test_trial_record_hides_unpublished_candidate_and_reads_legacy_trace(monkeypatch, tmp_path):
    from trial_record import build_record

    store = PlanStore(tmp_path)
    tools = FixtureTools()
    first = plan_trip(TripRequest.demo(), tools)
    directory = tmp_path / "trial"
    directory.mkdir()
    (directory / "000001.json").write_text(first.model_dump_json(), encoding="utf-8")
    store.save_trace("trial", TurnTrace(result_version=1, status="completed", model="legacy",
                                       commit_status="saved"))
    second = plan_trip(change_request(first.request, {"arrival": "2026-12-07T16:40"}), tools, first)
    save = store._write

    def fail_publish(path, entity):
        if path.name == "state.json":
            raise OSError("模拟发布失败")
        save(path, entity)

    monkeypatch.setattr(store, "_write", fail_publish)
    with pytest.raises(OSError, match="模拟发布失败"):
        store.commit_turn("trial", 0, first.version, Conversation(), second, source="demo_delay")

    record = build_record(PlanStore(tmp_path), "trial")
    assert record.latest_version == 1 and len(record.versions) == 1
    assert record.adopted_version == 1 and not record.adoptions
    assert record.versions[0].published_at is None
    assert record.versions[0].agent_trace.model == "legacy"
