"""Replays two known model outputs through AgentScope without an API key."""
import asyncio
import json

from agentscope.credential import DashScopeCredential
from agentscope.message import TextBlock, ToolCallBlock
from agentscope.model import ChatResponse, DashScopeChatModel

from agent import run_agent
from models import TripRequest
from tools import FixtureTools


class ReplayModel(DashScopeChatModel):
    def __init__(self, predefined_changes):
        super().__init__(credential=DashScopeCredential(api_key="offline-replay"),
                         model="fixture-replay", stream=False)
        self.changes = predefined_changes

    async def __call__(self, *args, **kwargs):
        if self.changes is not None:
            call = ToolCallBlock(id="trip-replay", name="build_itinerary",
                                 input=json.dumps({"changes": self.changes}, ensure_ascii=False))
            self.changes = None
            return ChatResponse(content=[call], is_last=True)
        return ChatResponse(content=[TextBlock(text="行程已重新核算，请查看安排和校验记录。")], is_last=True)


async def replay(tools, previous=None, *, delayed=False, report=None, reference=None):
    if delayed:
        changes = {"arrival": "2026-12-07T16:40"}
        prompt = f"我周一的火车晚点了，16:40 才到{tools.config.station}，保留已订酒店。"
    else:
        changes = TripRequest.demo(city=tools.city).model_dump(mode="json", exclude={"venue_checks"})
        prompt = f"两人周一至周三游{tools.city}，入住已订酒店，想去{tools.config.attraction}。"
    result = await run_agent(prompt, tools, previous, model=ReplayModel(changes), report=report, reference=reference)
    if result.plan is None:
        raise RuntimeError("演示未完成行程工具调用")
    return result.plan


async def main():
    tools = FixtureTools()
    original = await replay(tools)
    tools.trace.clear()
    changed = await replay(tools, original, delayed=True)
    print(f"已订酒店：{changed.hotel.name}")
    print(f"西博馆区：{original.visits[0].start:%m-%d %H:%M} → {changed.visits[0].start:%m-%d %H:%M}")
    print("校验记录：" + "；".join(f"{issue.observed}，要求 {issue.limit}" for issue in changed.conflicts))
    print(f"本轮路段查询：{sum(event.tool == 'get_route' for event in tools.trace)}")


if __name__ == "__main__":
    asyncio.run(main())
