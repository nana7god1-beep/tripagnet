from datetime import datetime, time, timedelta
from itertools import permutations, product

from models import Plan, Violation, Visit
from tools import ToolError
from validator import check_totals, check_visit


def collect(problems, new):
    if new not in problems:
        problems.append(new)


def _candidate(request, hotel, quote, start_station, end_station, rules, assignment, names, tools, version):
    plan = Plan(version=version, request=request, hotel=hotel, quote=quote, scenario=tools.scenario, status="ready")
    eps = timedelta(minutes=request.return_buffer_min)
    station_deadline = request.departure - eps

    def add_route(origin, destination, at, reason):
        leg = tools.get_route(origin, destination, at, request.mode, reason,
                              less_walking=request.preference == "less_walking")
        if origin.id != destination.id:
            plan.legs.append(leg)
        return leg.end

    for day in request.dates:
        origin = hotel or start_station
        start_of_day = datetime.combine(day, time())
        cursor = datetime.combine(day, time(9))
        booked = [slot for slot in request.visit_appointments.values() if slot.date() == day]
        if booked:
            cursor = min(cursor, max(start_of_day, min(booked) - timedelta(minutes=90)))
        if day == request.departure.date():
            cursor = min(cursor, max(start_of_day, station_deadline - timedelta(minutes=90)))
        if day == request.arrival.date():
            cursor = request.arrival
            if hotel is not None:
                cursor = add_route(start_station, hotel, cursor, "到站接驳")
        for place, assigned in assignment:
            if assigned != day:
                continue
            rule = rules[place.id]
            label = names[place.id]
            slot = request.visit_appointments.get(label)
            if day in request.closures.get(label, []):
                return [Violation(code="temporary_closure", object_name=place.name, observed=str(day), limit="用户确认临时关闭")]
            if rule.on(day) is None:
                return [Violation(code="closed", object_name=place.name, observed=str(day), limit="闭馆日")]
            cursor = add_route(origin, place, cursor, "衔接景点")
            if cursor.date() != day:
                return [Violation(code="day_end", object_name=place.name, observed=str(cursor), limit=str(day))]
            if slot and cursor > slot:
                return [Violation(code="appointment", object_name=place.name,
                                  observed=str(cursor), limit=f"预约入场 {slot:%m-%d %H:%M}")]
            check = check_visit(place, rule, slot or cursor)
            if isinstance(check, Violation):
                return [check]
            start, cursor = check
            if slot and start != slot:
                return [Violation(code="appointment", object_name=place.name,
                                  observed=str(start), limit=f"预约入场 {slot:%m-%d %H:%M}")]
            origin = place
            plan.visits.append(Visit(place=place, day=day, start=start, end=cursor, rule=rule))
        if day == request.departure.date():
            if hotel is not None and origin.id != hotel.id:
                cursor = add_route(origin, hotel, cursor, "返程前返回酒店取行李")
                origin = hotel
            start = max(cursor, station_deadline - timedelta(minutes=90))
            end = add_route(origin, end_station, start, "返程接驳")
            if end > station_deadline and start > cursor:
                if origin.id != end_station.id:
                    plan.legs.pop()
                earlier = max(cursor, station_deadline - (end - start) - timedelta(minutes=5))
                end = add_route(origin, end_station, earlier, "提前返程接驳")
            if end > station_deadline:
                return [Violation(code="return_buffer", object_name=end_station.name, observed=str(end),
                                  limit=f"{station_deadline} 前到站")]
        elif hotel is not None and origin.id != hotel.id:
            end = add_route(origin, hotel, cursor, "当日返回住宿")
            if end.date() != day:
                return [Violation(code="day_end", object_name=hotel.name, observed=str(end), limit=str(day))]

    plan.known_fen = request.rail_total_fen
    if quote is not None:
        if quote.total_fen is None:
            plan.pending.append("住宿报价")
        else:
            plan.known_fen += quote.total_fen
    for visit in plan.visits:
        plan.known_fen += request.travelers * (visit.rule.admission_fen or 0)
        if visit.rule.admission_fen is None:
            plan.pending.append(f"{visit.place.name} 门票费用")
        if tools.scenario == "online" and visit.rule.reservation:
            plan.pending.append(f"{visit.place.name} 开放例外及预约状态")
    for leg in plan.legs:
        plan.known_fen += request.travelers * (leg.fare_fen or 0)
    if any(leg.fare_fen is None for leg in plan.legs):
        plan.pending.append("交通费用")
    if request.walk_limit_m is not None and any(leg.walking_m is None for leg in plan.legs):
        plan.pending.append("每日步行上限")
    if plan.pending:
        plan.status = "partial"
    return check_totals(plan) or plan


def _score(plan):
    travel_time = sum(leg.duration_min for leg in plan.legs)
    walking = sum(leg.walking_m if leg.walking_m is not None else 10_000 for leg in plan.legs)
    if plan.request.preference == "less_walking":
        return (plan.status != "ready", walking, travel_time, plan.known_fen)
    return (plan.status != "ready", travel_time, walking, plan.known_fen)


def schedule(request, hotels, start_station, end_station, places, rules, tools, version, previous=None):
    problems = []
    best = None
    attempted = 0
    old_days = {visit.place.id: visit.day for visit in previous.visits} if previous else {}
    names = {place.id: name for place, name in zip(places, request.attractions)}
    choices = []
    for name in request.attractions:
        slot = request.visit_appointments.get(name)
        if slot and slot.date() not in request.dates:
            return Plan(version=version, request=request, scenario=tools.scenario, status="infeasible",
                        conflicts=[Violation(code="appointment", object_name=name,
                                             observed=str(slot), limit="预约日期需在行程期间")])
        choices.append([slot.date()] if slot else request.dates)
    assignments = list(product(*choices))
    if old_days:
        assignments.sort(key=lambda days: sum(old_days.get(place.id, day) != day
                                              for place, day in zip(places, days)))
    route_failure = False
    exhausted = False
    for hotel in hotels:
        quote = tools.get_stay_quote(hotel, request) if hotel is not None else None
        for days in assignments:
            place_days = tuple(zip(places, days))
            for order in permutations(place_days):
                if any(a[1] > b[1] for a, b in zip(order, order[1:])):
                    continue
                attempted += 1
                if attempted > (18 if tools.scenario == "online" else 180):
                    exhausted = True
                    break
                if sum(event.tool == "get_route" for event in tools.trace) >= 28 and tools.scenario == "online":
                    exhausted = True
                    break
                try:
                    candidate = _candidate(request, hotel, quote, start_station, end_station, rules, order, names, tools, version)
                except ToolError as exc:
                    route_failure = True
                    collect(problems, Violation(code=exc.code, object_name="交通", observed=str(exc), limit="需可用路线"))
                    continue
                if isinstance(candidate, list):
                    for issue in candidate:
                        collect(problems, issue)
                    continue
                if best is None or _score(candidate) < _score(best):
                    best = candidate
                if request.preference == "balanced":
                    break
            if exhausted or (best is not None and request.preference == "balanced" and best.hotel == hotel):
                break
        if exhausted:
            break
    if best:
        best.conflicts = problems
        return best
    return Plan(version=version, request=request, scenario=tools.scenario, conflicts=problems,
                status="partial" if route_failure or exhausted else "infeasible",
                pending=["需补查交通或缩小候选范围"] if route_failure or exhausted else [])
