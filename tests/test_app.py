from pathlib import Path

from streamlit.testing.v1 import AppTest

from context import Conversation
from session import PlanStore


def test_demo_shows_plan_difference(monkeypatch, tmp_path):
    monkeypatch.setenv("TRIP_RUNTIME_DIR", str(tmp_path))
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py").run()
    assert not app.exception
    app.button(key="initial").click().run()
    assert not app.exception
    assert any("第 1 版" in metric.value for metric in app.metric)
    app.button(key="delay").click().run()
    assert not app.exception
    assert any("第 2 版" in metric.value for metric in app.metric)
    assert any("12-07 14:35 → 12-09 09:30" in part.value for part in app.markdown)


def test_demo_preserves_versions_across_page_reload(monkeypatch, tmp_path):
    monkeypatch.setenv("TRIP_RUNTIME_DIR", str(tmp_path))
    script = Path(__file__).resolve().parents[1] / "app.py"
    initial = AppTest.from_file(script).run()
    initial.button(key="initial").click().run()
    initial.button(key="delay").click().run()
    reloaded = AppTest.from_file(script)
    reloaded.query_params["trip"] = initial.query_params["trip"]
    reloaded.run()
    assert not reloaded.exception
    assert any("第 2 版" in metric.value for metric in reloaded.metric)
    assert any("12-07 14:35 → 12-09 09:30" in part.value for part in reloaded.markdown)


def test_shanghai_can_be_selected_from_travel_assistant(monkeypatch, tmp_path):
    monkeypatch.setenv("TRIP_RUNTIME_DIR", str(tmp_path))
    script = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(script).run()
    assert app.title[0].value == "旅游助手 Agent"
    app.selectbox[0].set_value("上海").run()
    app.button(key="initial").click().run()
    assert not app.exception
    assert any("上海博物馆东馆" in entry.value for entry in app.markdown)


def test_demo_can_review_then_adopt_a_candidate_across_refresh(monkeypatch, tmp_path):
    monkeypatch.setenv("TRIP_RUNTIME_DIR", str(tmp_path))
    script = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(script).run()
    app.button(key="initial").click().run()
    assert any("尚未采用" in item.value for item in app.caption)
    app.button(key="adopt").click().run()
    assert any("第 1 版已采用" in item.value for item in app.success)
    app.button(key="delay").click().run()
    assert any("第 1 版" in item.value and "待复核" in item.value for item in app.warning)
    assert any("12-07 14:35 → 12-09 09:30" in item.value for item in app.markdown)

    reopened = AppTest.from_file(script)
    reopened.query_params["trip"] = app.query_params["trip"]
    reopened.run()
    reopened.button(key="adopt").click().run()
    assert not reopened.exception
    assert any("第 2 版已采用" in item.value for item in reopened.success)
    assert {widget.proto.label for widget in reopened.get("download_button")} >= {
        "下载试用记录 Markdown", "下载试用记录 JSON",
    }


def test_date_review_form_records_closure_and_preserves_adopted_baseline(monkeypatch, tmp_path):
    monkeypatch.setenv("TRIP_RUNTIME_DIR", str(tmp_path))
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py").run()
    app.button(key="initial").click().run()
    app.button(key="adopt").click().run()
    next(widget for widget in app.selectbox if widget.label == "当日开放状态").set_value("关闭")
    next(widget for widget in app.text_input if widget.label == "核验来源").set_value("模拟场馆临时公告")
    next(button for button in app.button if button.label == "保存核验并重算").click().run()

    assert not app.exception
    assert any("第 1 版" in item.value and "待复核" in item.value for item in app.warning)
    assert any("模拟场馆临时公告" in item.value for item in app.caption)
    latest, adopted, _ = PlanStore(tmp_path).review_snapshot(f"{app.session_state['session_id']}-offline")
    name = latest.request.attractions[0]
    assert latest.request.venue_checks[name][latest.request.arrival.date()].hours is None
    assert latest.visits[0].day != adopted.visits[0].day


def test_stale_adopt_click_cannot_confirm_unseen_candidate(monkeypatch, tmp_path):
    monkeypatch.setenv("TRIP_RUNTIME_DIR", str(tmp_path))
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py").run()
    app.button(key="initial").click().run()
    store = PlanStore(tmp_path)
    key = f"{app.session_state['session_id']}-offline"
    latest, _, state = store.review_snapshot(key)
    store.commit_turn(key, state.revision, latest.version, Conversation(revision=state.revision),
                      latest.model_copy(update={"version": latest.version + 1}))
    app.button(key="adopt").click().run()

    assert not app.exception
    assert any("候选行程已更新" in item.value for item in app.warning)
    assert store.review_snapshot(key)[1] is None


def test_expired_candidate_shows_recheck_and_disables_adoption(monkeypatch, tmp_path):
    from datetime import timedelta

    from models import Evidence, TripRequest
    from replan import plan_trip
    from tools import FixtureTools, now

    monkeypatch.setenv("TRIP_RUNTIME_DIR", str(tmp_path))
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py").run()
    plan = plan_trip(TripRequest.demo(), FixtureTools())
    plan.visits[0].day_evidence = Evidence(provider="人工场馆核验", status="user", reference="模拟公告",
                                           valid_until=now() - timedelta(seconds=1))
    key = f"{app.session_state['session_id']}-offline"
    PlanStore(tmp_path).commit_turn(key, 0, 0, Conversation(), plan)
    app.run()
    assert not app.exception
    assert app.button(key="adopt").disabled
    assert any("场馆证据待复核" == item.value for item in app.subheader)
