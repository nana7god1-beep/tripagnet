import asyncio
import json

from agentscope.message import TextBlock, ToolCallBlock
from agentscope.model import ChatResponse, DashScopeChatModel
from agentscope.credential import DashScopeCredential

from agent import run_agent
from models import TripRequest
from replan import plan_trip
from tools import FixtureTools


class ScriptedModel(DashScopeChatModel):
    async def __call__(self, *args, **kwargs):
        self.turns = getattr(self, "turns", 0) + 1
        if self.turns == 1:
            block = ToolCallBlock(id="replan", name="build_itinerary",
                                  input=json.dumps({"changes": {"arrival": "2026-12-07T16:40"}}))
            return ChatResponse(content=[block], is_last=True)
        return ChatResponse(content=[TextBlock(text="景点改到周三。")], is_last=True)


def test_agentscope_executes_itinerary_tool():
    tools = FixtureTools()
    original = plan_trip(TripRequest.demo(), tools)
    model = ScriptedModel(credential=DashScopeCredential(api_key="offline-test"), model="script", stream=False)
    result = asyncio.run(run_agent("晚点到 16:40", tools, original, model=model))
    assert result.plan is not None
    assert result.plan.version == 2
    assert result.plan.visits[0].day.isoformat() == "2026-12-09"
    assert result.answer == "景点改到周三。"


def test_deepseek_key_selects_function_calling_model(monkeypatch):
    from agent import configured_model, model_provider

    monkeypatch.setenv("DEEPSEEK_API_KEY", "offline-test")
    monkeypatch.setenv("DASHSCOPE_API_KEY", "offline-dashscope-test")
    monkeypatch.delenv("DEEPSEEK_MODEL", raising=False)
    assert model_provider() == "DeepSeek"
    model = configured_model()
    assert model.model == "deepseek-flash"
    assert model.parameters.thinking_enable is False


def test_dashscope_key_still_enables_qwen(monkeypatch):
    from agent import configured_model, model_provider

    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setenv("DASHSCOPE_API_KEY", "offline-test")
    monkeypatch.delenv("DASHSCOPE_MODEL", raising=False)
    assert model_provider() == "DashScope"
    assert configured_model().model == "qwen-plus"


def test_deepseek_http_round_trip_executes_and_returns_tool_result(monkeypatch):
    import httpx2
    from agentscope.credential import DeepSeekCredential
    from agentscope.model import DeepSeekChatModel

    from agent import configured_model

    bodies = []

    def mock_completion(request):
        assert request.url.host == "api.deepseek.com"
        body = json.loads(request.content)
        bodies.append(body)
        if len(bodies) == 1:
            message = {"role": "assistant", "tool_calls": [{
                "id": "call_replan", "type": "function",
                "function": {"name": "build_itinerary", "arguments": json.dumps({
                    "changes": {"arrival": "2026-12-07T16:40"},
                })},
            }]}
        else:
            message = {"role": "assistant", "content": "已把景点移到周三。"}
        return httpx2.Response(200, json={
            "id": "test-completion", "object": "chat.completion", "created": 0,
            "model": "deepseek-flash", "choices": [{
                "index": 0, "message": message,
                "finish_reason": "tool_calls" if len(bodies) == 1 else "stop",
            }],
        })

    async def run():
        async with httpx2.AsyncClient(transport=httpx2.MockTransport(mock_completion)) as client:
            configured = configured_model()
            model = DeepSeekChatModel(credential=DeepSeekCredential(api_key="offline-test"),
                                      model=configured.model, parameters=configured.parameters,
                                      stream=False, client_kwargs={"http_client": client})
            tools = FixtureTools()
            original = plan_trip(TripRequest.demo(), tools)
            return await run_agent("晚点到 16:40", tools, original, model=model)

    monkeypatch.setenv("DEEPSEEK_API_KEY", "offline-test")
    monkeypatch.delenv("DEEPSEEK_MODEL", raising=False)
    result = asyncio.run(run())
    assert len(bodies) == 2
    assert bodies[0]["thinking"] == {"type": "disabled"}
    assert any(item["role"] == "tool" and item["tool_call_id"] == "call_replan"
               and "2026-12-09T09:30:00" in item["content"] for item in bodies[1]["messages"])
    assert result.plan.visits[0].day.isoformat() == "2026-12-09"
    assert result.answer == "已把景点移到周三。"


def test_agent_trace_connects_model_tool_result_and_plan(tmp_path):
    from observability import TurnTrace
    from session import PlanStore

    tools = FixtureTools()
    original = plan_trip(TripRequest.demo(), tools)
    tools.begin_turn()
    model = ScriptedModel(credential=DashScopeCredential(api_key="offline-test"), model="script", stream=False)
    report = TurnTrace()
    result = asyncio.run(run_agent("晚点到 16:40", tools, original, model=model, report=report))
    assert result.plan.version == report.result_version == 2
    assert report.base_version == 1
    assert report.status == "completed"
    calls = [step for step in report.steps if step.kind == "tool"]
    assert calls[0].name == "build_itinerary"
    assert calls[0].arguments["changes"]["arrival"] == "2026-12-07T16:40"
    assert calls[0].result["status"] == "ready"
    assert "last_entry" in calls[0].result["conflicts"]
    assert len([step for step in report.steps if step.kind == "model"]) == 2
    store = PlanStore(tmp_path)
    store.save_trace("demo", report)
    assert store.latest_trace("demo") == report


def test_cancel_booking_uses_the_same_patch_as_other_trip_changes():
    from eval.dialogue import DialogueReplay

    name = "杭州西湖博物馆·西博馆区"
    tools = FixtureTools()
    request = TripRequest.demo(visit_appointments={name: "2026-12-07T15:00"},
                              closures={name: ["2026-12-07"]})
    previous = plan_trip(request, tools)
    model = DialogueReplay(["build_itinerary", {"changes": {"cancel_appointments": [name]}}])
    result = asyncio.run(run_agent("已取消预约，可以换日", tools, previous, model=model))
    assert result.plan.status == "ready"
    assert result.plan.request.visit_appointments == {}
    assert result.plan.visits[0].day.isoformat() == "2026-12-09"
