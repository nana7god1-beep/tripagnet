"""Prepare a readable trial report and a structured record from published trip history."""

import json
from datetime import datetime
from html import escape
from typing import Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, JsonValue

from models import Evidence, Plan
from observability import TurnTrace
from session import AdoptionEvent, CandidateSource, PlanStore


SOURCES = {
    "demo_initial": "生成原始演示行程",
    "demo_delay": "模拟列车晚点",
    "agent": "对话核算",
    "form": "行程表单核算",
    "venue_check": "保存场馆日期核验并重算",
}
STATUSES = {"ready": "已通过校验", "partial": "有事项待核验", "infeasible": "当前条件冲突"}
FIELDS = {
    "arrival": "到站时间", "departure": "返程时间", "station_in": "到达车站", "station_out": "返程车站",
    "travelers": "人数", "rooms": "房间数", "budget_fen": "预算（分）", "hotel_name": "酒店",
    "hotel_address": "酒店地址", "hotel_locked": "酒店锁定", "hotel_total_fen": "住宿总价（分）",
    "rail_total_fen": "城际车票总价（分）", "attractions": "必去景点", "visit_appointments": "入场预约",
    "closures": "已确认闭馆", "venue_checks": "场馆日期核验", "mode": "出行方式", "preference": "交通偏好",
    "walk_limit_m": "每日步行上限（米）", "return_buffer_min": "返程缓冲（分钟）",
}


class FieldChange(BaseModel):
    before: JsonValue
    after: JsonValue


class ReportedCall(BaseModel):
    name: str
    status: str
    reported_error: bool


class AgentSummary(BaseModel):
    trace_id: str
    model: str | None
    elapsed_ms: float
    model_calls: int
    map_http_attempts: int
    calls: list[ReportedCall]

    @classmethod
    def from_trace(cls, trace: TurnTrace):
        return cls(trace_id=trace.id, model=trace.model, elapsed_ms=trace.elapsed_ms,
                   model_calls=sum(step.kind == "model" for step in trace.steps),
                   map_http_attempts=trace.provider_http_attempts,
                   calls=[ReportedCall(name=step.name, status=step.status,
                                       reported_error=bool(step.result.get("reported_error")))
                          for step in trace.steps if step.kind == "tool"])


class TrialVersion(BaseModel):
    plan: Plan
    changes: dict[str, FieldChange]
    source: CandidateSource | None
    published_at: datetime | None
    agent_trace: AgentSummary | None


class TrialRecord(BaseModel):
    schema_version: Literal[1] = 1
    city: str
    scenario: str
    initial_version: int
    latest_version: int
    adopted_version: int | None
    adoptions: list[AdoptionEvent]
    versions: list[TrialVersion]


def build_record(store: PlanStore, session_id: str) -> TrialRecord | None:
    history, adoptions, adopted_version = store.trial_snapshot(session_id)
    if not history:
        return None
    versions = []
    previous = None
    for item in history:
        conditions = item.plan.request.model_dump(mode="json")
        changes = {name: FieldChange(before=previous[name], after=value) for name, value in conditions.items()
                   if previous is not None and previous[name] != value}
        versions.append(TrialVersion(plan=item.plan, changes=changes, source=item.source,
                                     published_at=item.published_at,
                                     agent_trace=AgentSummary.from_trace(item.trace) if item.trace else None))
        previous = conditions
    latest = history[-1].plan
    return TrialRecord(city=latest.request.city, scenario=latest.scenario, initial_version=history[0].plan.version,
                       latest_version=latest.version, adopted_version=adopted_version,
                       adoptions=adoptions, versions=versions)


def _text(value) -> str:
    return escape(" ".join(str(value).split()), quote=False)


def _value(value) -> str:
    if value is None:
        return "未填写"
    if isinstance(value, (list, dict, bool)):
        return _text(json.dumps(value, ensure_ascii=False))
    return _text(value)


def _time(value: datetime | None) -> str:
    if value is None:
        return "历史记录未保存时间"
    if value.tzinfo is not None:
        value = value.astimezone(ZoneInfo("Asia/Shanghai"))
    return value.strftime("%Y-%m-%d %H:%M:%S")


def _evidence(source: Evidence) -> str:
    when = f" · {_time(source.observed_at)}" if source.observed_at else ""
    expiry = f" · 复核期限 {_time(source.valid_until)}" if source.valid_until else ""
    return f"{_text(source.provider)} · {_text(source.reference)}{when}{expiry}"


def render_markdown(record: TrialRecord) -> str:
    mode = {"offline": "离线演示", "online": "高德在线"}.get(record.scenario, _text(record.scenario))
    adopted = f"第 {record.adopted_version} 版" if record.adopted_version else "尚未采用"
    lines = [f"# {_text(record.city)}行程试用记录", "", f"数据模式 · {mode}", "",
             f"原行程 · 第 {record.initial_version} 版  ", f"最新候选 · 第 {record.latest_version} 版  ",
             f"当前采用 · {adopted}", "", "## 采用记录", ""]
    lines.extend(f"- 第 {event.version} 版 · {_time(event.adopted_at)}" for event in record.adoptions)
    if not record.adoptions:
        lines.append("历史状态保留了采用版本，确认时间未知。" if record.adopted_version else "尚未确认采用。")

    for entry in record.versions:
        plan = entry.plan
        request = plan.request
        title = "原行程" if plan.version == record.initial_version else "重排候选"
        lines.extend(["", f"## 第 {plan.version} 版 · {title} · {STATUSES[plan.status]}", "",
                      f"- 触发 · {SOURCES.get(entry.source, '历史记录未保存触发方式')}",
                      f"- 记录时间 · {_time(entry.published_at)}",
                      f"- 到达 · {_text(request.station_in)} {_time(request.arrival)}",
                      f"- 返程 · {_text(request.station_out)} {_time(request.departure)}",
                      f"- 人数 {request.travelers} · 预算 ¥{request.budget_fen / 100:,.2f}",
                      f"- 必去景点 · {'、'.join(map(_text, request.attractions))}"])
        if plan.visits:
            lines.append(f"- 已知支出 · ¥{plan.known_fen / 100:,.2f}")
        if request.hotel_name:
            state = "已锁定" if request.hotel_locked else "待定"
            lines.append(f"- 住宿 · {_text(request.hotel_name)} · {state}")
        for name, appointment in request.visit_appointments.items():
            lines.append(f"- 已确认入场预约 · {_text(name)} {_time(appointment)}")
        for name, changed in entry.changes.items():
            label = FIELDS.get(name, name)
            detail = "记录已更新" if name == "venue_checks" else f"{_value(changed.before)} → {_value(changed.after)}"
            lines.append(f"- 条件变化 · {label} · {detail}")
        for venue, checks in request.venue_checks.items():
            for day, check in sorted(checks.items()):
                state = "关闭"
                if check.hours:
                    hours = check.hours
                    admission = f"¥{check.admission_fen / 100:,.2f}/人" if check.admission_fen is not None else "费用待核验"
                    reservation = {"required": "需预约", "not_required": "无需预约"}.get(check.reservation, "预约待核验")
                    state = f"{hours.opens:%H:%M}–{hours.closes:%H:%M} 开放 · {hours.last_entry:%H:%M} 停止入场"
                    state += f" · {admission} · {reservation}"
                lines.append(f"- 日期核验 · {_text(venue)} {day} · {state} · {_text(check.reference)} · {_time(check.checked_at)}")
                if check.valid_until:
                    lines.append(f"- 复核期限 · {_time(check.valid_until)}")
        for visit in plan.visits:
            lines.append(f"- 参观 · {_text(visit.place.name)} {_time(visit.start)}–{visit.end:%H:%M}")
            lines.append(f"- 参观依据 · {_evidence(visit.day_evidence or visit.rule.evidence)}")
            if visit.calendar_evidence:
                lines.append(f"- 假期依据 · {_evidence(visit.calendar_evidence)}")
            if visit.admission_evidence and visit.admission_fen is not None:
                lines.append(f"- 门票 · ¥{visit.admission_fen / 100:,.2f}/人 · {_evidence(visit.admission_evidence)}")
        for leg in plan.legs:
            lines.append(f"- 接驳 · {_time(leg.start)} {_text(leg.origin.name)} → {_text(leg.destination.name)}"
                         f" · {leg.duration_min} 分钟 · {_evidence(leg.evidence)}")
        for stop in plan.prechecked_stops:
            days = "、".join(map(str, stop.allowed_days))
            lines.append(f"- 初筛日期 · {_text(stop.name)} · {days} · {_evidence(stop.evidence)}")
        for issue in plan.conflicts:
            lines.append(f"- 校验记录 · {_text(issue.object_name)} · {_text(issue.observed)} · {_text(issue.limit)}")
            if issue.evidence:
                lines.append(f"- 校验依据 · {_evidence(issue.evidence)}")
        if plan.pending:
            lines.append(f"- 待核验 · {'、'.join(map(_text, plan.pending))}")
        if entry.agent_trace:
            trace = entry.agent_trace
            lines.append(f"- Agent · {_text(trace.model or '未知模型')} · 模型调用 {trace.model_calls} 次"
                         f" · 地图 HTTP 尝试 {trace.map_http_attempts} 次 · Agent 回合耗时 {trace.elapsed_ms:.0f} 毫秒")
    lines.extend(["", "## 人工复核", "", "- 结果（可采用 / 待核验 / 确实无解） · 待填写",
                  "- 人工处理耗时 · 待填写", "- Agent 辅助处理耗时 · 待填写", "- 人工补查项与关键约束错误 · 待填写"])
    return "\n".join(lines) + "\n"
