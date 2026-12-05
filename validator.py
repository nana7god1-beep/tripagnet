from datetime import datetime, timedelta

from models import Plan, Violation


def check_visit(place, rule, arrival):
    hours = rule.on(arrival.date())
    if hours is None:
        return Violation(code="closed", object_name=place.name, observed=str(arrival.date()), limit="闭馆日")
    start = max(arrival, datetime.combine(arrival.date(), hours.opens))
    end = start + timedelta(minutes=rule.duration_min)
    if start.time() > hours.last_entry:
        return Violation(code="last_entry", object_name=place.name, observed=start.strftime("%m-%d %H:%M"),
                         limit=f"{hours.last_entry:%H:%M} 停止入场")
    if end > datetime.combine(arrival.date(), hours.closes):
        return Violation(code="closing", object_name=place.name, observed=end.strftime("%m-%d %H:%M"),
                         limit=f"{hours.closes:%H:%M} 闭馆")
    return start, end


def check_totals(plan: Plan) -> list[Violation]:
    request = plan.request
    problems = []
    if plan.known_fen > request.budget_fen:
        problems.append(Violation(code="budget", object_name="整单", observed=f"¥{plan.known_fen/100:.2f}",
                                  limit=f"¥{request.budget_fen/100:.2f}"))
    for day in request.dates:
        distance = sum(leg.walking_m or 0 for leg in plan.legs if leg.start.date() == day)
        if request.walk_limit_m is not None and distance > request.walk_limit_m:
            problems.append(Violation(code="walking", object_name=str(day), observed=f"{distance} m",
                                      limit=f"{request.walk_limit_m} m"))
    return problems
