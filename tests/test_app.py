from pathlib import Path

from streamlit.testing.v1 import AppTest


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
