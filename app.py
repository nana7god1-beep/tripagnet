import asyncio
import os
from datetime import date, datetime, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from uuid import UUID, uuid4

import streamlit as st

from agent import model_provider, run_agent
from capacity import ProviderBusy, map_lookup
from cities import CITIES

from models import Hours, Plan, TripRequest, VenueDayCheck, local_datetime
from observability import TurnTrace
from replan import change_request, plan_trip
from session import PlanStore, VersionConflict
from tools import AmapTools, FixtureTools, ToolError, now
from trial_record import build_record, render_markdown
from visit_calendar import recorded_venue_day

st.set_page_config(page_title="旅游助手 Agent", page_icon="🚆", layout="wide")
st.title("旅游助手 Agent")
st.caption("核验景点、住宿和接驳，比较重排候选后确认采用。")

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
old, adopted, conversation = store.review_snapshot(session_id)
st.sidebar.caption("路线和住宿为演示数据。" if not online else "路线为高德估算，酒店价格由用户提供。")


def apply(plan: Plan | None, state=None, report=None, *, source=None):
    global adopted, conversation
    if plan is not None:
        plan = plan.model_copy(update={"trace": tools.trace.copy()})
    if state is None:
        state = conversation.model_copy(update={"draft": {}})
    try:
        conversation = store.commit_turn(session_id, conversation.revision, old.version if old else 0,
                                         state, plan, source=source, report=report)
        if report is not None:
            report.commit_status = "saved"
    except VersionConflict as exc:
        if report is not None:
            report.commit_status = "stale"
        latest, adopted, conversation = store.review_snapshot(session_id)
        st.warning(str(exc))
        return latest
    finally:
        if report is not None:
            store.save_trace(session_id, report)
    return plan


def run(request, previous, *, state=None, source="form"):
    tools.begin_turn()
    return apply(plan_trip(request, tools, previous, reference=adopted), state, source=source)


def adopt_candidate(version, revision):
    try:
        store.adopt(session_id, version, revision)
    except (ValueError, VersionConflict) as exc:
        st.session_state.adoption_error = str(exc)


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


def show_evidence(source):
    label = source.provider
    if source.reference.startswith(("https://", "http://")):
        label = f"[{label}]({source.reference})"
    elif source.status == "user":
        label = f"{label} · {source.reference}"
    if source.observed_at:
        label += f" · {source.observed_at:%Y-%m-%d}"
    if source.valid_until:
        label += f" · 复核期限 {local_datetime(source.valid_until):%Y-%m-%d %H:%M}"
    st.caption(label)


def record_venue_check(request, previous):
    spots = {name: entry for name in request.attractions if (entry := tools.catalogue_rule(name))}
    if not spots:
        return None
    with st.expander("场馆日期核验"):
        name = st.selectbox("核验场馆", list(spots), key=f"check-venue-{tag}")
        selected_day = st.selectbox("核验日期", request.dates, key=f"check-date-{tag}")
        canonical, rule = spots[name]
        saved = recorded_venue_day(request, canonical, rule, selected_day)
        expired = bool(saved and saved.as_evidence().expired_at(now()))
        if expired:
            st.warning("上次核验已过期，请核对来源后重新保存。")
        guidance = rule.reservation_guidance
        if online and guidance and not guidance.evidence.expired_at(now()):
            st.caption(guidance.note)
            show_evidence(guidance.evidence)
        hours = saved.hours if saved and saved.hours else rule.on(selected_day) or rule.hours
        reservations = {None: "待核验", "not_required": "无需预约", "required": "需预约"}
        with st.form(f"venue-check-{tag}-{previous.version}-{name}-{selected_day}"):
            statuses = ["请按来源核验", "开放", "关闭"]
            status = statuses[1 if saved.hours else 2] if saved and not expired else statuses[0]
            selected_status = st.selectbox("当日开放状态", statuses, index=statuses.index(status))
            st.caption("时间预填为馆方常规值或上次核验值，请按当日来源核对。")
            cols = st.columns(3)
            opens = cols[0].time_input("开放时间", hours.opens)
            entry = cols[1].time_input("停止入场", hours.last_entry)
            closes = cols[2].time_input("闭馆时间", hours.closes)
            selection = st.selectbox("预约要求", list(reservations), format_func=reservations.get,
                                     index=list(reservations).index(saved.reservation if saved else None))
            price = st.text_input("门票费用（元/人）", "" if not saved or saved.admission_fen is None
                                  else str(Decimal(saved.admission_fen) / 100), placeholder="免费填 0")
            source = st.text_input("核验来源", saved.reference if saved else "", placeholder="馆方公告网址或核验记录")
            review_hours = st.number_input("复核间隔（小时）", min_value=1, value=24, step=1)
            submitted = st.form_submit_button("保存核验并重算")
        if submitted:
            try:
                if selected_status == statuses[0]:
                    raise ValueError("请选择当日开放状态")
                is_open = selected_status == "开放"
                checked_at = now()
                check = VenueDayCheck(
                    hours=Hours(opens=opens, last_entry=entry, closes=closes) if is_open else None,
                    admission_fen=fen(price) if is_open and price.strip() else None,
                    reservation=selection if is_open else None,
                    reference=source, checked_at=checked_at, valid_until=checked_at + timedelta(hours=review_hours),
                )
                checks = {**request.venue_checks, canonical: {**request.venue_checks.get(canonical, {}), selected_day: check}}
                # A new dated review supersedes the earlier manually entered closure for this spot and date.
                closures = request.closures.copy()
                if name in closures:
                    closures[name] = [day for day in closures[name] if day != selected_day]
                return run(change_request(request, {"venue_checks": checks, "closures": closures}), previous,
                           state=conversation, source="venue_check")
            except (ValueError, InvalidOperation, OverflowError) as exc:
                st.error(f"请检查核验内容。{exc}")
        show_evidence(rule.evidence)
        if saved:
            st.caption(f"最近核验 · {saved.checked_at:%Y-%m-%d %H:%M} · {saved.reference}")
    return None


plan = old
if not online:
    from demo import replay
    st.caption(f"{city}演示使用固定的模型工具调用，通过 AgentScope 执行。")
    first, second = st.columns(2)
    if first.button("生成原始行程", key="initial", type="primary"):
        tools.cache.clear()
        tools.begin_turn()
        report = TurnTrace()
        plan = apply(asyncio.run(replay(tools, old, report=report)), report=report, source="demo_initial")
    can_delay = plan is not None and plan.request.arrival.date().isoformat() == "2026-12-07"
    if second.button("模拟晚点至 16:40", key="delay", disabled=not can_delay):
        tools.begin_turn()
        report = TurnTrace()
        plan = apply(asyncio.run(replay(tools, plan, delayed=True, report=report, reference=adopted)),
                     report=report, source="demo_delay")

if provider:
    st.sidebar.caption(f"聊天模型 · {provider}")
    if prompt := st.chat_input("例如：周一火车晚点到 16:40，酒店已订"):
        tools.begin_turn()
        report = TurnTrace()
        with st.spinner("正在核对行程和数据来源"):
            try:
                turn = asyncio.run(run_agent(prompt, tools, old, conversation=conversation, report=report,
                                             execution="compact", reference=adopted))
            except ProviderBusy as exc:
                store.save_trace(session_id, report)
                st.warning(str(exc))
            except Exception:
                store.save_trace(session_id, report)
                st.warning(f"模型本轮未完成。原因类型 {report.error_type or '未知'} · 记录 {report.id[:8]}")
            else:
                saved = apply(turn.plan, turn.conversation, report, source="agent")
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

checked_plan = record_venue_check(plan.request, plan)
if checked_plan is not None:
    plan = checked_plan

latest = plan
versions = store.versions(session_id)
if len(versions) > 1:
    shown = st.sidebar.selectbox("查看行程版本", versions[::-1], format_func=lambda i: f"第 {i} 版",
                                 key=f"display-{tag}-{plan.version}")
    if shown != plan.version:
        plan = store.get(session_id, shown)

if feedback := st.session_state.pop("adoption_error", None):
    st.warning(feedback)
review_time = now()
latest_expired = latest.expired_venue_names(review_time)
if latest_expired and (adopted is None or adopted.version != latest.version):
    st.warning("候选的场馆证据已过期，请重新核验 · " + "、".join(latest_expired))
if adopted is None:
    st.caption("尚未采用行程。核算通过后可确认采用候选。")
elif adopted.expired_venue_names(review_time):
    st.warning(f"第 {adopted.version} 版仍是已采用版本，场馆证据已过期，出行前待复核。")
elif adopted.request != latest.request or conversation.draft:
    st.warning(f"第 {adopted.version} 版已采用，最新条件有变化，出行前待复核。")
elif adopted.version == latest.version:
    st.success(f"第 {adopted.version} 版已采用")
else:
    st.caption(f"第 {adopted.version} 版已采用，当前有新的重排候选。")
if plan.version == latest.version and (adopted is None or adopted.version != latest.version):
    st.button("确认采用此行程", key="adopt", type="primary", on_click=adopt_candidate,
              args=(latest.version, conversation.revision),
              disabled=not latest.can_adopt or bool(conversation.draft) or bool(latest_expired))

with st.expander("试用记录"):
    record = build_record(store, session_id)
    if record:
        st.caption("导出本会话的版本变化、核验依据和采用记录。")
        left, right = st.columns(2)
        filename = f"trip-review-{record.latest_version}"
        left.download_button("下载试用记录 Markdown", render_markdown(record), file_name=f"{filename}.md",
                             mime="text/markdown", on_click="ignore")
        right.download_button("下载试用记录 JSON", record.model_dump_json(indent=2), file_name=f"{filename}.json",
                              mime="application/json", on_click="ignore")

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
st.subheader("场馆证据待复核" if plan.expired_venue_names(review_time) else status[plan.status])

previous = adopted if adopted and adopted.version < plan.version else None
if previous is None and plan.version - 1 in versions:
    previous = store.get(session_id, plan.version - 1)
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

if plan.prechecked_stops:
    with st.container(border=True):
        st.markdown("**已核查的开放日期**")
        for stop in plan.prechecked_stops:
            days = "、".join(f"{day:%m-%d}" for day in stop.allowed_days)
            st.write(f"{stop.name} · {days}")
            if stop.appointment:
                st.caption(f"保留用户提供的预约 {stop.appointment:%m-%d %H:%M}")
            if stop.evidence.reference.startswith("https://"):
                st.caption(f"[{stop.evidence.provider}]({stop.evidence.reference})")
        st.caption("这些是按已知开放规则筛出的日期，具体到达时间与接驳仍待核算。")
if plan.pending:
    st.warning("待确认 · " + "、".join(dict.fromkeys(plan.pending)))
if plan.conflicts:
    with st.expander("校验记录", expanded=True):
        for issue in plan.conflicts:
            st.write(f"{issue.object_name} · {issue.observed}，要求 {issue.limit}")
            if issue.evidence:
                show_evidence(issue.evidence)
    if plan.status != "ready" and not plan.visits:
        actions = {
            "appointment": "确认能否改约，或调整此前的交通与游览。",
            "temporary_closure": "换一个开放日期，或更换景点；已有预约需单独确认。",
            "return_buffer": "缩减返程当天的安排，或调整返程票。",
            "walking": "改用公交或减少须到访的地点。",
            "budget": "核对报价和预算，或调整住宿与必去景点。",
            "unknown_rule": "先从景区官网确认开放时间，再选择已核实的景点规划。",
            "holiday_unverified": "核对场馆当天的公告后，在场馆日期核验中保存记录。",
            "venue_check_expired": "已保留旧核验的来源，可在场馆日期核验中更新。",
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
            items = []
            for visit in visits:
                label = f"参观 {visit.place.name} · 至 {visit.end:%H:%M}"
                if visit.admission_evidence and visit.admission_fen is not None:
                    label += f" · 门票 {currency(visit.admission_fen)}/人"
                sources = [visit.day_evidence or visit.rule.evidence, visit.calendar_evidence]
                if visit.admission_evidence not in sources:
                    sources.append(visit.admission_evidence)
                items.append((visit.start, label, sources))
            items += [(leg.start, f"{leg.origin.name} → {leg.destination.name} · {leg.duration_min} 分钟"
                       + (f" · {' / '.join(leg.details)}" if leg.details else ""), [leg.evidence]) for leg in legs]
            if not items:
                st.write("自由活动")
            for start, description, sources in sorted(items, key=lambda item: item[0]):
                st.write(f"**{start:%H:%M}**　{description}")
                for source in filter(None, sources):
                    show_evidence(source)

with st.expander("工具调用记录"):
    if trace:
        for item in trace:
            st.caption(f"{item['tool']} · {item['reason']} · {item['status']} · {item['elapsed_ms']} ms")
    else:
        st.caption("本轮复用已有数据。")
