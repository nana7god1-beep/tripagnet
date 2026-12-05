from models import Plan, TripRequest, Violation
from planner import schedule
from tools import ToolError, TravelTools, place_label


def change_request(request: TripRequest, changes: dict) -> TripRequest:
    hotel_changed = any(name in changes and changes[name] != getattr(request, name)
                        for name in ("hotel_name", "hotel_address"))
    if request.hotel_locked and hotel_changed and "hotel_locked" not in changes:
        raise ValueError("酒店已锁定，请明确确认更换")
    unexpected = set(changes) - set(TripRequest.model_fields)
    if unexpected:
        raise ValueError(f"无法识别行程字段：{', '.join(sorted(unexpected))}")
    raw = request.model_dump()
    raw.update(changes)
    if changes.get("hotel_name", request.hotel_name) != request.hotel_name and "hotel_address" not in changes:
        raw["hotel_address"] = None
    if "hotel_total_fen" not in changes and any(
        name in changes and raw[name] != getattr(request, name)
        for name in ("hotel_name", "hotel_address", "travelers", "rooms")
    ):
        raw["hotel_total_fen"] = None
    updated = TripRequest.model_validate(raw)
    if "hotel_total_fen" not in changes and updated.dates != request.dates:
        updated.hotel_total_fen = None
    return updated


def resolve_place(tools, kind, query, address=None):
    keyword, _, legacy_address = query.partition(" @ ")
    qualifier = address or legacy_address
    places = tools.search_places(kind, keyword)
    if qualifier:
        label = place_label(qualifier)
        places = [place for place in places if label in place_label(place.address)]
    label = place_label(keyword)
    exact = [place for place in places if label == place_label(place.name)]
    if len(exact) == 1:
        return exact[0]
    if len(places) == 1:
        return places[0]
    if not places:
        target = f"{keyword} @ {qualifier}" if qualifier else keyword
        raise ToolError("unknown_place", f"未找到 {target}")
    suggestions = " / ".join(f"{place.name} @ {place.address}" for place in places)
    raise ToolError("ambiguous_place", f"{query} 有多个候选，请指定地址。{suggestions}")


def plan_trip(request: TripRequest, tools: TravelTools, previous: Plan | None = None) -> Plan:
    version = previous.version + 1 if previous else 1
    try:
        if request.city != tools.city:
            raise ToolError("city_mismatch", f"请在侧栏切换到{request.city}后重新规划")
        inbound = resolve_place(tools, "station", request.station_in)
        outbound = resolve_place(tools, "station", request.station_out)
        if not request.needs_lodging:
            hotels = [None]
        elif (previous and previous.hotel and previous.request.hotel_locked
                and request.hotel_name == previous.request.hotel_name
                and request.hotel_address == previous.request.hotel_address):
            hotels = [previous.hotel]
        elif request.hotel_name:
            hotels = [resolve_place(tools, "hotel", request.hotel_name, request.hotel_address)]
        else:
            hotels = tools.search_places("hotel", "")[:2]
        if not hotels:
            raise ToolError("unknown_place", "请指定酒店或酒店区域")
        places = [resolve_place(tools, "attraction", name) for name in request.attractions]
        if len({place.id for place in places}) != len(places):
            raise ToolError("ambiguous_place", "多个景点名称指向同一个地点，请确认馆区")
        rules = {place.id: tools.get_visit_rules(place) for place in places}
        return schedule(request, hotels, inbound, outbound, places, rules, tools, version, previous)
    except ToolError as exc:
        return Plan(version=version, request=request, status="partial", scenario=tools.scenario,
                    pending=["需补齐地点、开放规则或交通数据"],
                    conflicts=[Violation(code=exc.code, object_name="数据工具", observed=str(exc), limit="需确认")])
