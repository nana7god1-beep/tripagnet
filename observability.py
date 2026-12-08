"""Application traces for AgentScope turns. Raw model prompts and responses stay outside the trace."""

import json
import os
import re
from time import perf_counter
from uuid import uuid4

from agentscope.event import (
    ModelCallEndEvent,
    ModelCallStartEvent,
    ToolCallDeltaEvent,
    ToolCallEndEvent,
    ToolCallStartEvent,
    ToolResultEndEvent,
    ToolResultTextDeltaEvent,
)
from pydantic import BaseModel, Field

from models import TraceEvent

TRACE_INPUTS = {
    "query", "kind", "name", "origin", "destination", "departure_at", "mode", "start_date", "end_date",
    "city", "arrival", "departure", "station_in", "station_out", "attractions", "visit_appointments",
    "closures", "cancel_appointments", "hotel_locked", "walk_limit_m", "return_buffer_min",
}


def _parse_object(raw):
    try:
        result = json.loads(raw)
    except (ValueError, TypeError):
        return {}
    return result if isinstance(result, dict) else {}


def _arguments(raw):
    value = _parse_object(raw)
    selected = {name: item for name, item in value.items() if name in TRACE_INPUTS}
    if isinstance(value.get("changes"), dict):
        changes = value["changes"]
        selected["changed_fields"] = sorted(changes)
        selected["changes"] = {name: item for name, item in changes.items() if name in TRACE_INPUTS}
    text = json.dumps(selected, ensure_ascii=False)
    for name in ("DEEPSEEK_API_KEY", "DASHSCOPE_API_KEY", "AMAP_KEY"):
        if secret := os.getenv(name):
            text = text.replace(secret, "[redacted]")
    return json.loads(re.sub(r"sk-[A-Za-z0-9_-]{12,}", "[redacted]", text))


class TraceStep(BaseModel):
    kind: str
    name: str
    status: str = "started"
    elapsed_ms: float | None = None
    arguments: dict = Field(default_factory=dict)
    result: dict = Field(default_factory=dict)
    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_input_tokens: int | None = None


class TurnTrace(BaseModel):
    id: str = Field(default_factory=lambda: uuid4().hex)
    status: str = "started"
    model: str | None = None
    base_version: int | None = None
    result_version: int | None = None
    elapsed_ms: float = 0
    context_chars: int = 0
    provider_http_attempts: int = 0
    steps: list[TraceStep] = Field(default_factory=list)
    queries: list[TraceEvent] = Field(default_factory=list)
    result_codes: list[str] = Field(default_factory=list)
    error_type: str | None = None
    error_status: int | None = None
    commit_status: str | None = None


class EventRecorder:
    def __init__(self, report: TurnTrace):
        self.report = report
        self.model_call = None
        self.tools = {}

    def accept(self, event):
        if isinstance(event, ModelCallStartEvent):
            step = TraceStep(kind="model", name=event.model_name)
            self.report.steps.append(step)
            self.model_call = (step, perf_counter())
            self.report.model = event.model_name
        elif isinstance(event, ModelCallEndEvent) and self.model_call is not None:
            step, start = self.model_call
            step.elapsed_ms = round((perf_counter() - start) * 1000, 2)
            step.status = str(event.finished_reason)
            step.input_tokens = event.input_tokens
            step.output_tokens = event.output_tokens
            step.cache_input_tokens = event.cache_input_tokens
        elif isinstance(event, ToolCallStartEvent):
            step = TraceStep(kind="tool", name=event.tool_call_name)
            self.report.steps.append(step)
            self.tools[event.tool_call_id] = (step, perf_counter(), [], [])
        elif isinstance(event, (ToolCallDeltaEvent, ToolCallEndEvent, ToolResultTextDeltaEvent, ToolResultEndEvent)):
            entry = self.tools.get(event.tool_call_id)
            if entry is None:
                return
            step, start, arguments, output = entry
            if isinstance(event, ToolCallDeltaEvent):
                arguments.append(event.delta)
            elif isinstance(event, ToolCallEndEvent):
                step.arguments = _arguments("".join(arguments))
            elif isinstance(event, ToolResultTextDeltaEvent):
                output.append(event.delta)
            else:
                step.elapsed_ms = round((perf_counter() - start) * 1000, 2)
                step.status = str(event.state)
                fields = _parse_object("".join(output))
                step.result = {key: fields[key] for key in ("status", "missing", "saved", "invalid_fields") if key in fields}
                if "error" in fields:
                    step.result["reported_error"] = True
                if isinstance(fields.get("conflicts"), list):
                    step.result["conflicts"] = [issue["code"] for issue in fields["conflicts"]
                                                if isinstance(issue, dict) and "code" in issue]
