from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from context import Conversation
from models import TripRequest
from replan import plan_trip
from session import PlanStore, VersionConflict
from tools import FixtureTools


def test_interrupted_publication_keeps_plan_and_context_together(monkeypatch, tmp_path):
    store = PlanStore(tmp_path)
    first = plan_trip(TripRequest.demo(), FixtureTools())
    old_context = store.commit_turn("demo", 0, 0, Conversation().record("第一轮", "已规划"), first)
    second = first.model_copy(update={"version": 2})
    next_context = old_context.record("第二轮", "已改期")
    original_write = store._write

    def fail_state(path, entity):
        if path.name in {"conversation.json", "state.json"}:
            raise OSError("模拟写入中断")
        return original_write(path, entity)

    monkeypatch.setattr(store, "_write", fail_state)
    with pytest.raises(OSError, match="写入中断"):
        store.commit_turn("demo", old_context.revision, first.version, next_context, second)
    assert store.latest("demo") == first
    assert store.conversation("demo") == old_context
    assert store.versions("demo") == [1]

    monkeypatch.setattr(store, "_write", original_write)
    saved = store.commit_turn("demo", old_context.revision, first.version, next_context, second)
    assert saved.recent[-1].question == "第二轮"
    assert store.latest("demo") == second


def test_concurrent_writers_publish_only_one_matching_revision(tmp_path):
    store = PlanStore(tmp_path)
    first = plan_trip(TripRequest.demo(), FixtureTools())
    store.save("demo", first)
    barrier = Barrier(2)

    def writer(label):
        instance = PlanStore(tmp_path)
        barrier.wait(timeout=4)
        draft = Conversation().record(label, "已完成")
        plan = first.model_copy(update={"version": 2, "pending": [label]})
        try:
            instance.commit_turn("demo", 0, 1, draft, plan)
        except VersionConflict:
            return None
        return label

    with ThreadPoolExecutor(max_workers=2) as pool:
        winners = [label for label in pool.map(writer, ["甲", "乙"]) if label]
    assert len(winners) == 1
    assert store.latest("demo").pending == winners
    assert store.conversation("demo").recent[-1].question == winners[0]


def test_reads_legacy_session_and_preserves_plan_history(tmp_path):
    store = PlanStore(tmp_path)
    directory = tmp_path / "legacy"
    directory.mkdir()
    first = plan_trip(TripRequest.demo(), FixtureTools())
    conversation = Conversation().record("旧会话", "已规划").committed()
    (directory / "000001.json").write_text(first.model_dump_json(), encoding="utf-8")
    (directory / "conversation.json").write_text(conversation.model_dump_json(), encoding="utf-8")
    second = first.model_copy(update={"version": 2})
    store.commit_turn("legacy", 1, 1, conversation.record("新会话", "已改期"), second)
    assert store.versions("legacy") == [1, 2]
    assert store.get("legacy", 1) == first
    assert store.latest("legacy") == second
    assert store.conversation("legacy").revision == 2
