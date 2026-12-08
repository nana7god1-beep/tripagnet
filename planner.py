from dataclasses import replace
from datetime import datetime, time, timedelta
from itertools import permutations, product

from models import Plan, PrecheckedStop, Violation, Visit
from tools import ToolError
from validator import check_totals, check_visit
from visit_calendar import DATE_REVIEW_CODES, VenueDay, venue_day


def collect(problems, new):
    if new not in problems:
        problems.append(new)


def visit_details(request, name, rule, day, checked_at, *, online):
    checked = day.check
    price, source = rule.admission_fen, None
    if checked and checked.admission_fen is not None:
        price, source = checked.admission_fen, day.evidence
    elif online and rule.standard_admission and not rule.standard_admission.evidence.expired_at(checked_at):
        price, source = rule.standard_admission.amount_fen, rule.standard_admission.evidence
    pending = ["门票费用"] if price is None else []
    if checked and checked.reservation == "required" and name not in request.visit_appointments:
        pending.append("需确认预约入场时刻")
    elif online and rule.reservation and not (checked and checked.reservation):
        pending.append("开放例外及预约状态")
    return price, pending, source


def _candidate(request, hotel, quote, start_station, end_station, rules, calendars, assignment, names, tools, version,
               checked_at):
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
            resolved = calendars[place.id][day]
            label = names[place.id]
            slot = request.visit_appointments.get(label)
            cursor = add_route(origin, place, cursor, "衔接景点")
            if cursor.date() != day:
                return [Violation(code="day_end", object_name=place.name, observed=str(cursor), limit=str(day))]
            if slot and cursor > slot:
                return [Violation(code="appointment", object_name=place.name,
                                  observed=str(cursor), limit=f"预约入场 {slot:%m-%d %H:%M}")]
            check = check_visit(place.name, resolved.hours, rule.duration_min, slot or cursor)
            if isinstance(check, Violation):
                return [check]
            start, cursor = check
            if slot and start != slot:
                return [Violation(code="appointment", object_name=place.name,
                                  observed=str(start), limit=f"预约入场 {slot:%m-%d %H:%M}")]
            origin = place
            plan.visits.append(Visit(place=place, day=day, start=start, end=cursor, rule=rule,
                                     day_evidence=resolved.evidence, calendar_evidence=resolved.calendar_evidence))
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
        day = calendars[visit.place.id][visit.day]
        price, pending, source = visit_details(request, names[visit.place.id], visit.rule, day, checked_at,
                                               online=tools.scenario == "online")
        visit.admission_fen = price
        visit.admission_evidence = source
        plan.known_fen += request.travelers * (price or 0)
        plan.pending.extend(f"{visit.place.name} {item}" for item in pending)
    for leg in plan.legs:
        plan.known_fen += request.travelers * (leg.fare_fen or 0)
    if any(leg.fare_fen is None for leg in plan.legs):
        plan.pending.append("交通费用")
    if request.walk_limit_m is not None and any(leg.walking_m is None for leg in plan.legs):
        plan.pending.append("每日步行上限")
    if plan.pending:
        plan.status = "partial"
    return check_totals(plan) or plan


def calendar_entries(request, name, canonical, rule, checked_at, *, online):
    appointment = request.visit_appointments.get(name)
    if appointment and appointment.date() not in request.dates:
        day = appointment.date()
        problem = Violation(code="appointment", object_name=name, observed=str(appointment), limit="预约日期需在行程期间")
        return {day: VenueDay(problem=problem)}
    entries = {}
    for day in ([appointment.date()] if appointment else request.dates):
        resolved = venue_day(request, name, canonical, rule, day, checked_at, online=online)
        entries[day] = resolved
        if resolved.hours is not None:
            earliest = datetime.combine(day, resolved.hours.opens)
            result = check_visit(name, resolved.hours, rule.duration_min, appointment or earliest)
            if isinstance(result, Violation):
                entries[day] = replace(resolved, problem=result)
            elif appointment and result[0] != appointment:
                problem = Violation(code="appointment", object_name=name, observed=str(appointment),
                                    limit=f"{resolved.hours.opens:%H:%M} 后才可入场")
                entries[day] = replace(resolved, problem=problem)
    return entries


def prechecked_stop(request, name, rule, entries):
    days = [day for day, entry in entries.items() if entry.problem is None]
    if not days:
        return None
    return PrecheckedStop(name=name, allowed_days=days, appointment=request.visit_appointments.get(name),
                          evidence=rule.evidence)


def catalogue_fallback(request, tools, checked_at):
    stops = []
    reviews = []
    for name in request.attractions:
        matched = tools.catalogue_rule(name)
        if not matched or not matched[1].venue:
            continue
        canonical, rule = matched
        entries = calendar_entries(request, name, canonical, rule, checked_at, online=tools.scenario == "online")
        stop = prechecked_stop(request, name, rule, entries)
        if stop:
            stops.append(stop)
        reviews.extend(entry.problem for entry in entries.values()
                       if entry.problem and entry.problem.code in DATE_REVIEW_CODES)
    return stops, reviews


def _score(plan):
    travel_time = sum(leg.duration_min for leg in plan.legs)
    walking = sum(leg.walking_m if leg.walking_m is not None else 10_000 for leg in plan.legs)
    if plan.request.preference == "less_walking":
        return (plan.status != "ready", walking, travel_time, plan.known_fen)
    return (plan.status != "ready", travel_time, walking, plan.known_fen)


def schedule(request, hotels, start_station, end_station, places, rules, tools, version, previous=None, *, checked_at):
    problems = []
    best = None
    attempted = 0
    old_days = {visit.place.id: visit.day for visit in previous.visits} if previous else {}
    names = {place.id: name for place, name in zip(places, request.attractions)}
    online = tools.scenario == "online"
    calendars = {place.id: calendar_entries(request, names[place.id], place.name, rules[place.id], checked_at,
                                            online=online)
                 for place in places}
    blocked = [[entry.problem for entry in entries.values()] for entries in calendars.values()
               if all(entry.problem for entry in entries.values())]
    hard_blocks = [issue for issues in blocked if all(issue.code not in DATE_REVIEW_CODES for issue in issues)
                   for issue in issues]
    if hard_blocks:
        return Plan(version=version, request=request, scenario=tools.scenario, status="infeasible",
                    conflicts=hard_blocks)
    assignments = list(product(*(calendars[place.id] for place in places)))
    if request.venue_checks:
        missing = {(place.id, day): len(visit_details(request, names[place.id], rules[place.id], entry, checked_at,
                                                     online=online)[1])
                   for place in places for day, entry in calendars[place.id].items()}

        def assignment_key(days):
            return (sum(missing[place.id, day] for place, day in zip(places, days)),
                    sum(old_days.get(place.id, day) != day for place, day in zip(places, days)))

        assignments.sort(key=assignment_key)
    elif old_days:
        assignments.sort(key=lambda days: sum(old_days.get(place.id, day) != day for place, day in zip(places, days)))
    route_failure = False
    exhausted = False
    for hotel in hotels:
        quote = tools.get_stay_quote(hotel, request) if hotel is not None else None
        for days in assignments:
            place_days = tuple(zip(places, days))
            closed = [calendars[place.id][day].problem for place, day in place_days
                      if calendars[place.id][day].problem]
            if closed:
                for issue in closed:
                    collect(problems, issue)
                continue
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
                    candidate = _candidate(request, hotel, quote, start_station, end_station,
                                           rules, calendars, order, names, tools, version, checked_at)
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
    calendar_pending = any(issue.code in DATE_REVIEW_CODES for issue in problems)
    if route_failure or exhausted or calendar_pending:
        stops = [prechecked_stop(request, names[place.id], rules[place.id], calendars[place.id]) for place in places]
        pending = ["核验场馆当日开放状态"] if calendar_pending else []
        if route_failure or exhausted:
            pending.append("交通耗时、返程余量和总费用待核验")
        return Plan(version=version, request=request, scenario=tools.scenario, status="partial",
                    conflicts=problems, prechecked_stops=[stop for stop in stops if stop], pending=pending)
    return Plan(version=version, request=request, scenario=tools.scenario, status="infeasible", conflicts=problems)
