import asyncio
import json
import os
from dataclasses import dataclass
from datetime import date, datetime
from time import perf_counter
from typing import Literal

from agentscope.agent import Agent, ReActConfig
from agentscope.credential import DashScopeCredential, DeepSeekCredential
from agentscope.message import Msg, TextBlock
from agentscope.model import DashScopeChatModel, DeepSeekChatModel
from agentscope.permission import PermissionBehavior, PermissionDecision
from agentscope.tool import FunctionTool, Toolkit
from pydantic import ValidationError

from capacity import ProviderBusy, model_slots
from context import Conversation, InvalidTripField
from models import Mode, Plan, TripRequest
from observability import EventRecorder, TurnTrace
from replan import change_request, plan_trip, resolve_place
from tools import ToolError, TravelTools, now

PROMPT = """你是旅游助手，在界面选定的城市内规划。
以当前版本为已确认的行程，以结构化草稿为待合并的用户条件。保留显式约束。
新规划需要到离站的目的地当地日期与时刻、车站、人数、总预算、必去景点。
每次提供或修改行程条件都用 build_itinerary。它会保存已收集字段，并在条件齐全时直接排程；
返回 missing 时追问列出的字段。仅当用户明确要求先记录时才传 在 changes 中设置 draft_only=true。相对日期参考当前当地日期。
已预约的景点将名称映射为具体日期和入场时刻（visit_appointments），临时闭馆将名称映射为受影响日期列表（closures）。
这些字段是用户确认的旅行事实，既有预约一律保留，只有用户明确取消预约才在 changes 中填 cancel_appointments。
自然语言修改用 build_itinerary，只传用户明确改动的字段。金额用人民币分，时间用 ISO 本地 datetime。
已订酒店仅在用户明确取消或更换时解除锁定。改人数或日期时只有用户给出新报价才传 hotel_total_fen。
单独咨询交通时可以用 lookup_route；如果用户要修改整段行程，请调用 build_itinerary。
用户问天气或雨天备选时用 lookup_weather。只报告已返回日期，预报是建议依据，调整既有预约须先问用户。
可以用 search_places 查询候选；出现同名酒店请让用户确认地址，将候选名称与地址分别写入 hotel_name 和 hotel_address。缺失数据与不可行分别解释。
回应只引用工具给出的安排与冲突，路线和价格沿用工具的状态。没有新安排就说明原因，不自行添加地点或报价。
"""


@dataclass
class AgentTurn:
    answer: str
    plan: Plan | None
    usage: dict | None
    conversation: Conversation
    trace: TurnTrace


def model_provider() -> Literal["DeepSeek", "DashScope"] | None:
    if os.getenv("DEEPSEEK_API_KEY"):
        return "DeepSeek"
    if os.getenv("DASHSCOPE_API_KEY"):
        return "DashScope"
    return None


def configured_model():
    provider = model_provider()
    if provider == "DeepSeek":
        return DeepSeekChatModel(
            credential=DeepSeekCredential(api_key=os.environ["DEEPSEEK_API_KEY"]),
            model=os.environ.get("DEEPSEEK_MODEL", "deepseek-flash"),
            parameters=DeepSeekChatModel.Parameters(thinking_enable=False),
            stream=False, max_retries=1,
            client_kwargs={"timeout": 25},
        )
    if provider is None:
        raise RuntimeError("请设置 DEEPSEEK_API_KEY 或 DASHSCOPE_API_KEY")
    return DashScopeChatModel(
        credential=DashScopeCredential(api_key=os.environ["DASHSCOPE_API_KEY"]),
        model=os.environ.get("DASHSCOPE_MODEL", "qwen-plus"),
        stream=False, max_retries=1,
        client_kwargs={"timeout": 25},
    )


async def run_agent(message: str, tools: TravelTools, previous: Plan | None = None,
                    history: list[str] | None = None, model=None, *, conversation: Conversation | None = None,
                    report: TurnTrace | None = None, include_recent=True, as_of: date | None = None) -> AgentTurn:
    trace = report if report is not None else TurnTrace()
    trace.base_version = previous.version if previous else None
    started = perf_counter()
    initial_query_count = len(tools.trace)
    try:
        turn = await _run_agent(message, tools, previous, history, model, conversation, trace, include_recent, as_of)
    except Exception as exc:
        trace.status = "busy" if isinstance(exc, ProviderBusy) else "error"
        trace.error_type = trace.error_type or type(exc).__name__
        trace.error_status = getattr(exc, "status_code", None)
        raise
    else:
        trace.status = "completed"
        if turn.plan:
            trace.result_version = turn.plan.version
            trace.result_codes = list(dict.fromkeys(issue.code for issue in turn.plan.conflicts))
        return turn
    finally:
        trace.elapsed_ms = round((perf_counter() - started) * 1000, 2)
        trace.queries = tools.trace[initial_query_count:]


async def _run_agent(message, tools, previous, history, model, conversation, trace, include_recent, as_of):
    plan = None
    state = conversation or Conversation()
    attempts = 0
    permission = PermissionDecision(behavior=PermissionBehavior.ALLOW, message="使用行程工具")

    def record_constraints(changes: dict) -> dict:
        """保存用户已明确给出的待规划字段，用于下一轮续聊。"""
        nonlocal state
        if changes.get("city", tools.city) != tools.city:
            return {"error": "请先在侧栏选择目标城市", "invalid_fields": ["city"]}
        try:
            state = state.remember(changes)
        except InvalidTripField as exc:
            return {"error": str(exc), "invalid_fields": [exc.field]}
        return {"saved": sorted(state.draft)}

    def build_itinerary(changes: dict) -> dict:
        """保存本轮条件。条件齐全时规划并校验行程，缺少条件时返回所需字段。draft_only 仅用于用户要求暂不规划。"""
        nonlocal plan, attempts
        if attempts >= 3:
            return {"error": "本轮已达到规划次数，请用户确认需要调整的条件"}
        attempts += 1
        changes = changes.copy()
        draft_only = changes.pop("draft_only", False)
        cancel_appointments = changes.pop("cancel_appointments", [])
        recorded = record_constraints(changes)
        if "error" in recorded or draft_only:
            return recorded
        patch = state.draft.copy()
        if previous:
            for name in ("visit_appointments", "closures"):
                if name in patch:
                    existing = previous.request.model_dump(mode="json")[name]
                    patch[name] = {**existing, **patch[name]}
        if cancel_appointments:
            existing = previous.request.visit_appointments if previous else {}
            bookings = patch.get("visit_appointments", existing)
            patch["visit_appointments"] = {name: at for name, at in bookings.items() if name not in cancel_appointments}
        if previous is None:
            required = ("arrival", "departure", "station_in", "station_out", "travelers", "budget_fen", "attractions")
            missing = [field for field in required if field not in patch]
            if missing:
                return {**recorded, "status": "need_input", "missing": missing}
        try:
            request = change_request(previous.request, patch) if previous else TripRequest.model_validate(
                {"city": tools.city, **patch})
        except ValidationError as exc:
            return {"error": str(exc), "invalid_fields": [".".join(map(str, item["loc"])) or "__trip__"
                                                        for item in exc.errors(include_input=False)]}
        except ValueError as exc:
            return {"error": str(exc), "invalid_fields": ["__trip__"]}
        plan = plan_trip(request, tools, previous)
        return {
            "status": plan.status, "hotel": plan.hotel.name if plan.hotel else None,
            "visits": [{"place": visit.place.name, "time": visit.start.isoformat()} for visit in plan.visits],
            "known_fen": plan.known_fen, "pending": plan.pending,
            "conflicts": [issue.model_dump() for issue in plan.conflicts[:6]],
        }

    def search_places(kind: Literal["hotel", "station", "attraction"], query: str) -> dict:
        """在当前城市查询候选地点，返回名称和地址以确认同名实体。"""
        try:
            places = [{"name": p.name, "address": p.address} for p in tools.search_places(kind, query)]
            return {"places": places, **({"selected_fields": {"hotel_name": "name", "hotel_address": "address"}}
                                         if kind == "hotel" else {})}
        except ToolError as exc:
            return {"status": exc.code, "error": str(exc)}

    def get_visit_rules(name: str) -> dict:
        """查询官方目录支持的馆区与入场截止规则。"""
        try:
            place = resolve_place(tools, "attraction", name)
            return tools.get_visit_rules(place).model_dump(mode="json")
        except ToolError as exc:
            return {"status": exc.code, "error": str(exc)}

    def lookup_route(
        origin: str, destination: str, departure_at: str,
        origin_kind: Literal["hotel", "station", "attraction"],
        destination_kind: Literal["hotel", "station", "attraction"],
        mode: Mode = "transit",
    ) -> dict:
        """查询单段点到点步行或公交路线；departure_at 使用 ISO 格式的目的地当地时间。"""
        try:
            at = datetime.fromisoformat(departure_at)
            if at.tzinfo is not None:
                raise ValueError("时间需为目的地当地时间")
            start = resolve_place(tools, origin_kind, origin)
            end = resolve_place(tools, destination_kind, destination)
            return tools.get_route(start, end, at, mode, "按用户请求查询交通").model_dump(mode="json")
        except ToolError as exc:
            return {"status": exc.code, "error": str(exc)}
        except ValueError as exc:
            return {"status": "need_input", "error": str(exc)}

    def lookup_weather(start_date: str, end_date: str) -> dict:
        """查询当前城市的天气预报，日期为 YYYY-MM-DD。"""
        try:
            start, end = date.fromisoformat(start_date), date.fromisoformat(end_date)
            days = tools.get_weather(start, end)
        except ToolError as exc:
            return {"status": exc.code, "error": str(exc)}
        except ValueError:
            return {"status": "need_input", "error": "请明确查询日期"}
        return {"days": [day.model_dump(mode="json") for day in days],
                "coverage": "仅覆盖返回的日期"}

    patch_schema = TripRequest.model_json_schema()
    patch_schema.pop("required", None)
    patch_schema["properties"].update({
        "draft_only": {"type": "boolean", "description": "用户明确要求仅记录时为 true"},
        "cancel_appointments": {"type": "array", "items": {"type": "string"},
                                "description": "用户明确取消预约的景点名称"},
    })
    build_schema = {"type": "object", "properties": {"changes": patch_schema},
                    "required": ["changes"], "additionalProperties": False}
    toolset = Toolkit(tools=[
        FunctionTool(func, permission=permission, is_concurrency_safe=False,
                     input_schema=build_schema if func is build_itinerary else None)
        for func in (search_places, get_visit_rules, lookup_route, lookup_weather, build_itinerary)
    ])
    agent = Agent(name="旅游助手", system_prompt=PROMPT, model=model or configured_model(),
                  toolkit=toolset, react_config=ReActConfig(max_iters=6))
    context = {
        "当前行程条件": previous.request.model_dump(mode="json") if previous else None,
        "当前城市": tools.city,
        "当前当地日期": (as_of or now().date()).isoformat(),
        "当前行程版本": previous.version if previous else None,
        **state.model_context(include_recent=include_recent),
        "历史用户输入": (history or [])[-2:],
        "本轮用户输入": message,
        "字段": TripRequest.model_json_schema(),
    }
    acquired = model is None
    if acquired and not model_slots.acquire(blocking=False):
        raise ProviderBusy("模型当前请求较多，请稍后再试，或者用表单核算")
    serialized = json.dumps(context, ensure_ascii=False)
    trace.context_chars = len(serialized)
    message_block = Msg(name="访客", role="user", content=[TextBlock(text=serialized)])
    recorder = EventRecorder(trace)

    async def collect_reply():
        response = None
        async for event in agent.reply_stream(message_block, yield_final_msg=True):
            if isinstance(event, Msg):
                response = event
            else:
                recorder.accept(event)
        if response is None:
            raise RuntimeError("模型未返回最终消息")
        return response

    try:
        response = await asyncio.wait_for(collect_reply(), timeout=90)
    finally:
        if acquired:
            model_slots.release()
    if response.error:
        trace.error_type = str(response.error.type)
        raise RuntimeError("模型未能完成本轮请求，请重试或使用表单规划")
    answer = "\n".join(block.text for block in response.content if isinstance(block, TextBlock))
    answer = answer or "行程结果见下方。"
    if plan is not None:
        state = state.model_copy(update={"draft": {}})
    return AgentTurn(answer, plan, response.usage.model_dump() if response.usage else None,
                     state.record(message, answer), trace)
