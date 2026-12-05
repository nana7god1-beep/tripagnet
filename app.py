import asyncio
import os
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from uuid import UUID, uuid4

import streamlit as st

from agent import model_provider, run_agent
from capacity import ProviderBusy, map_lookup
from cities import CITIES

from models import Plan, TripRequest
from observability import TurnTrace
from replan import change_request, plan_trip
from session import PlanStore, VersionConflict
from tools import AmapTools, FixtureTools, ToolError

st.set_page_config(page_title="旅游助手 Agent", page_icon="🚆", layout="wide")
st.title("旅游助手 Agent")
st.caption("安排景点、住宿和接驳。改期后查看受影响的日程及原因。")

if "session_id" not in st.session_state:
    try:
        session_id = UUID(st.query_params.get("trip", "")).hex
    except ValueError:
        session_id = uuid4().hex
    st.query_params["trip"] = session_id
    st.session_state.session_id = session_id
    st.session_state.tools = {}

live_key = os.getenv("AMAP_KEY")
provider = model_provider()
mode = st.sidebar.radio("数据来源", ["离线演示", "高德在线"] if live_key else ["离线演示"])
online = mode == "高德在线"
default_city = st.query_params.get("city")
city = st.sidebar.selectbox("目的地", list(CITIES), index=list(CITIES).index(default_city) if default_city in CITIES else 0)
if city != default_city:
    st.query_params["city"] = city
tag = "online" if online else "offline"
if city != "杭州":
    tag = f"{tag}-{city}"
if tag not in st.session_state.tools:
    st.session_state.tools[tag] = AmapTools(live_key, city) if online else FixtureTools(city)
tools = st.session_state.tools[tag]
store = PlanStore(Path(os.getenv("TRIP_RUNTIME_DIR", ".runtime")))
session_id = f"{st.session_state.session_id}-{tag}"
old, conversation = store.snapshot(session_id)
st.sidebar.caption("路线和住宿为演示数据。" if not online else "路线为高德估算，酒店价格由用户提供。")


def apply(plan: Plan | None, state=None, report=None):
    global conversation
    if plan is not None:
        plan = plan.model_copy(update={"trace": tools.trace.copy()})
    if state is None:
        state = conversation.model_copy(update={"draft": {}})
    try:
        conversation = store.commit_turn(session_id, conversation.revision, old.version if old else 0, state, plan)
        if report is not None:
            report.commit_status = "saved"
    except VersionConflict as exc:
        if report is not None:
            report.commit_status = "stale"
        latest, conversation = store.snapshot(session_id)
        st.warning(str(exc))
        return latest
    finally:
        if report is not None:
            store.save_trace(session_id, report)
    return plan


def run(request, previous):
    tools.begin_turn()
    return apply(plan_trip(request, tools, previous))


def input_lines(raw):
    values = {}
    for row in raw.splitlines():
        if not row.strip():
            continue
        name, separator, value = row.partition("=")
        if not separator or not name.strip() or not value.strip():
            raise ValueError("请按“景点名称 = 日期或时间”填写")
        if name.strip() in values:
            raise ValueError(f"请合并 {name.strip()} 的重复记录")
        values[name.strip()] = value.strip()
    return values


def fen(text):
    value = Decimal(text.strip())
    if not value.is_finite() or value != value.quantize(Decimal("0.01")):
        raise ValueError("金额最多两位小数")
    return int(value * 100)


def currency(value):
    return f"¥{value / 100:,.2f}"


plan = old
if not online:
    from demo import replay
    st.caption(f"{city}演示使用固定的模型工具调用，通过 AgentScope 执行。")
    first, second = st.columns(2)
    if first.button("生成原始行程", key="initial", type="primary"):
        tools.cache.clear()
        tools.begin_turn()
        report = TurnTrace()
        plan = apply(asyncio.run(replay(tools, old, report=report)), report=report)
    can_delay = plan is not None and plan.request.arrival.date().isoformat() == "2026-12-07"
    if second.button("模拟晚点至 16:40", key="delay", disabled=not can_delay):
        tools.begin_turn()
        report = TurnTrace()
        plan = apply(asyncio.run(replay(tools, plan, delayed=True, report=report)), report=report)

if provider:
    st.sidebar.caption(f"聊天模型 · {provider}")
    if prompt := st.chat_input("例如：周一火车晚点到 16:40，酒店已订"):
        tools.begin_turn()
        report = TurnTrace()
        with st.spinner("正在核对行程和数据来源"):
            try:
                turn = asyncio.run(run_agent(prompt, tools, old, conversation=conversation, report=report))
            except ProviderBusy as exc:
                store.save_trace(session_id, report)
                st.warning(str(exc))
            except Exception:
                store.save_trace(session_id, report)
                st.warning(f"模型本轮未完成。原因类型 {report.error_type or '未知'} · 记录 {report.id[:8]}")
            else:
                saved = apply(turn.plan, turn.conversation, report)
                if saved is not None:
                    plan = saved
                if turn.usage:
                    st.caption(f"模型 token · {turn.usage}")
    for exchange in conversation.recent:
        with st.chat_message("user"):
            st.write(exchange.question)
        with st.chat_message("assistant"):
            st.write(exchange.answer)

if conversation.draft:
    with st.expander("已收集的条件"):
        labels = {"station_in": "进站", "station_out": "返程车站", "arrival": "到站",
                  "departure": "发车", "budget_fen": "总预算", "travelers": "人数", "attractions": "必去景点"}
        for field, value in conversation.draft.items():
            if field.endswith("_fen") and value is not None:
                value = currency(value)
            st.write(f"{labels.get(field, field)} · {value}")

with st.sidebar.expander("行程表单", expanded=online):
    form_request = old.request if old else TripRequest.demo(city=city)
    if online and old is None:
        form_request = form_request.model_copy(update={"hotel_name": None, "hotel_locked": False, "hotel_total_fen": None})
    with st.form(f"trip-{tag}-{old.version if old else 0}"):
        arrival = st.text_input("到站时间", form_request.arrival.isoformat(timespec="minutes"))
        departure = st.text_input("返程发车时间", form_request.departure.isoformat(timespec="minutes"))
        station_in = st.text_input("到达车站", form_request.station_in)
        station_out = st.text_input("返程车站", form_request.station_out)
        spots = st.text_input("必去景点，以逗号分隔", "，".join(form_request.attractions))
        hotel = st.text_input("酒店名称", form_request.hotel_name or "")
        hotel_address = st.text_input("酒店地址或商圈", form_request.hotel_address or "")
        lock = st.checkbox("酒店已订", value=form_request.hotel_locked)
        shown_quote = "" if form_request.hotel_total_fen is None else str(form_request.hotel_total_fen / 100)
        quote = st.text_input("本次住宿总价（元，可留空）", shown_quote)
        travelers = st.number_input("人数", 1, 12, form_request.travelers)
        rooms = st.number_input("房间数", 1, 12, form_request.rooms)
        budget = st.text_input("总预算（元）", str(form_request.budget_fen / 100))
        rail = st.text_input("已购城际车票总价（元）", str(form_request.rail_total_fen / 100))
        walk_limit = st.number_input("每日步行上限（米，0 表示不限）", 0, value=form_request.walk_limit_m or 0)
        transit = st.selectbox("出行方式", ["公交", "步行"], index=int(form_request.mode == "walking"))
        prefer = st.checkbox("优先减少步行", value=form_request.preference == "less_walking")
        buffer_min = st.number_input("返程提前到站（分钟）", 15, 180, form_request.return_buffer_min)
        appointment_lines = "\n".join(f"{name} = {at.isoformat(timespec='minutes')}"
                                      for name, at in form_request.visit_appointments.items())
        appointment_text = st.text_area("已订入场时间", appointment_lines,
                                        placeholder=f"{CITIES[city].attraction} = 2026-12-07T15:00")
        closure_lines = "\n".join(f"{name} = {', '.join(map(str, days))}"
                                  for name, days in form_request.closures.items())
        closure_text = st.text_area("已确认临时关闭日期", closure_lines,
                                   placeholder=f"{CITIES[city].attraction} = 2026-12-07")
        submitted = st.form_submit_button("核算行程")
    if submitted:
        try:
            changes = {"arrival": datetime.fromisoformat(arrival), "departure": datetime.fromisoformat(departure),
                       "station_in": station_in.strip(), "station_out": station_out.strip(),
                       "attractions": [item.strip() for item in spots.replace("，", ",").split(",") if item.strip()],
                       "hotel_name": hotel.strip() or None, "hotel_address": hotel_address.strip() or None, "hotel_locked": lock,
                       "travelers": travelers, "rooms": rooms, "budget_fen": fen(budget), "rail_total_fen": fen(rail),
                       "walk_limit_m": walk_limit or None, "mode": "transit" if transit == "公交" else "walking",
                       "preference": "less_walking" if prefer else "balanced"}
            changes["return_buffer_min"] = buffer_min
            changes["visit_appointments"] = {name: datetime.fromisoformat(at)
                                               for name, at in input_lines(appointment_text).items()}
            changes["closures"] = {name: [date.fromisoformat(dt.strip()) for dt in days.replace("，", ",").split(",")]
                                   for name, days in input_lines(closure_text).items()}
            if quote != shown_quote or old is None:
                changes["hotel_total_fen"] = fen(quote) if quote.strip() else None
            request = change_request(form_request, changes)
            plan = run(request, old)
        except (ValueError, InvalidOperation) as exc:
            st.error(f"请检查输入。{exc}")

if online:
    with st.sidebar.expander("地图服务 · 进程累计"):
        metrics = map_lookup.stats()
        st.write(f"上游查询 {metrics['upstream']} · 并发合并 {metrics['joined']} · 缓存命中 {metrics['cached']}")
        st.write(f"峰值并发 {metrics['peak']} · 排队超时 {metrics['rejected']}")

latest_trace = store.latest_trace(session_id)
if latest_trace:
    with st.expander("Agent 执行轨迹"):
        st.caption(f"{latest_trace.model or '待调用'} · {latest_trace.status} · {latest_trace.elapsed_ms:.0f} ms")
        for step in latest_trace.steps:
            tokens = f" · {step.input_tokens or 0} 输入 / {step.output_tokens or 0} 输出 token" if step.kind == "model" else ""
            st.write(f"**{step.name}** · {step.status}{tokens}")
            if step.arguments or step.result:
                st.json({"输入": step.arguments, "结果": step.result}, expanded=False)
        st.download_button("下载本轮 JSON", latest_trace.model_dump_json(indent=2),
                           file_name=f"agent-{latest_trace.id[:8]}.json", mime="application/json")

if plan is None:
    st.info("生成原始行程，再模拟列车晚点。" if not online else "填写出发时间、返程时间、预算和景点以开始规划。")
    st.stop()

versions = store.versions(session_id)
if len(versions) > 1:
    shown = st.sidebar.selectbox("查看行程版本", versions[::-1], format_func=lambda i: f"第 {i} 版",
                                 key=f"display-{tag}-{plan.version}")
    if shown != plan.version:
        plan = store.get(session_id, shown)

with st.expander("行前天气"):
    if st.button("查询行程日期预报", key=f"forecast-{tag}-{plan.version}"):
        tools.begin_turn()
        try:
            forecast = tools.get_weather(plan.request.arrival.date(), plan.request.departure.date())
        except ToolError as exc:
            st.info(str(exc))
        else:
            for day in forecast:
                temperatures = [f"{t}°C" for t in (day.night_temp_c, day.day_temp_c) if t is not None]
                st.write(f"{day.day:%m-%d} · {day.condition} · {' / '.join(temperatures)}")
                if day.evidence.observed_at:
                    st.caption(f"发布于 {day.evidence.observed_at:%m-%d %H:%M}")
            st.caption(f"{forecast[0].evidence.provider} · 仅显示有预报的日期")
            if any("雨" in day.condition or "雪" in day.condition for day in forecast):
                st.info("部分日期可能降水。可把可调整的户外景点移到其他日期，已预约项目先核对改约条件。")

status = {"ready": "已通过校验", "partial": "有事项待确认", "infeasible": "当前条件冲突"}
version, amount, remaining, tool_count = st.columns(4)
version.metric("行程版本", f"第 {plan.version} 版")
amount.metric("已知支出", currency(plan.known_fen) if plan.visits else "待核算")
remaining.metric("预算扣除已知支出", currency(plan.remaining_fen()) if plan.visits else "待核算")
trace = [event.model_dump() for event in plan.trace]
tool_count.metric("本轮工具查询", len(trace))
st.subheader(status[plan.status])

previous = store.get(session_id, plan.version - 1) if plan.version - 1 in versions else None
if previous:
    before = {v.place.id: v for v in previous.visits}
    changes = []
    for v in plan.visits:
        earlier = before.pop(v.place.id, None)
        if earlier is None:
            changes.append(f"新增 {v.place.name} · {v.start:%m-%d %H:%M}")
        elif v.start != earlier.start:
            changes.append(f"{v.place.name} · {earlier.start:%m-%d %H:%M} → {v.start:%m-%d %H:%M}")
    if plan.hotel and previous.hotel and plan.hotel.id == previous.hotel.id and plan.request.hotel_locked:
        changes.insert(0, f"保留已订酒店 · {plan.hotel.name}")
    if plan.visits:
        changes.extend(f"撤出原安排 · {v.place.name}" for v in before.values())
    if changes:
        with st.container(border=True):
            st.markdown("**这次调整**")
            for change in changes:
                st.markdown(change)
    elif not plan.visits and previous.visits:
        st.info(f"本次未生成可用行程。原方案仍可在本地版本记录中查看（第 {previous.version} 版）。")

if plan.pending:
    st.warning("待确认 · " + "、".join(dict.fromkeys(plan.pending)))
if plan.conflicts:
    with st.expander("校验记录", expanded=True):
        for issue in plan.conflicts:
            st.write(f"{issue.object_name} · {issue.observed}，要求 {issue.limit}")
    if plan.status != "ready" and not plan.visits:
        actions = {
            "appointment": "确认能否改约，或调整此前的交通与游览。",
            "temporary_closure": "换一个开放日期，或更换景点；已有预约需单独确认。",
            "return_buffer": "缩减返程当天的安排，或调整返程票。",
            "walking": "改用公交或减少须到访的地点。",
            "budget": "核对报价和预算，或调整住宿与必去景点。",
            "unknown_rule": "先从景区官网确认开放时间，再选择已核实的景点规划。",
            "busy": "地图服务繁忙，可以稍后重试，原方案仍可查看。",
            "rate_limited": "地图供应商限流，稍后再核算可保留已有行程。",
        }
        for action in dict.fromkeys(actions[issue.code] for issue in plan.conflicts if issue.code in actions):
            st.info(action)

if plan.hotel:
    st.markdown(f"**住宿** · {plan.hotel.name} · {plan.hotel.address}")
    if plan.quote:
        st.caption(f"住宿费用 · {currency(plan.quote.total_fen) if plan.quote.total_fen is not None else '待询价'}"
                   f" · {plan.quote.check_in} 至 {plan.quote.check_out} · {plan.quote.evidence.reference}")
if plan.visits:
    for day in plan.request.dates:
        with st.container(border=True):
            st.markdown(f"**{day:%m 月 %d 日}**")
            visits = [v for v in plan.visits if v.day == day]
            legs = [leg for leg in plan.legs if leg.start.date() == day]
            walking = sum(leg.walking_m or 0 for leg in legs)
            st.caption(f"已知步行 {walking:,} m" + (" · 部分路段距离待确认" if any(leg.walking_m is None for leg in legs) else ""))
            items = [(v.start, f"参观 {v.place.name} · 至 {v.end:%H:%M}", v.rule.evidence) for v in visits]
            items += [(leg.start, f"{leg.origin.name} → {leg.destination.name} · {leg.duration_min} 分钟"
                       + (f" · {' / '.join(leg.details)}" if leg.details else ""), leg.evidence) for leg in legs]
            if not items:
                st.write("自由活动")
            for start, description, source in sorted(items, key=lambda item: item[0]):
                st.write(f"**{start:%H:%M}**　{description}")
                if source.reference.startswith("https://"):
                    st.caption(f"[{source.provider}]({source.reference})")
                else:
                    st.caption(source.provider)

with st.expander("工具调用记录"):
    if trace:
        for item in trace:
            st.caption(f"{item['tool']} · {item['reason']} · {item['status']} · {item['elapsed_ms']} ms")
    else:
        st.caption("本轮复用已有数据。")
