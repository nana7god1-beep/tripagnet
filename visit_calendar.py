import json
from dataclasses import dataclass
from datetime import date, datetime
from functools import lru_cache
from pathlib import Path

from models import Evidence, Hours, TripRequest, VenueDayCheck, Violation, VisitRule, local_datetime
from tools import place_label


DATE_REVIEW_CODES = {"holiday_unverified", "venue_check_expired"}


@lru_cache(maxsize=1)
def public_holidays():
    path = Path(__file__).with_name("fixtures") / "public_holidays_cn.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        int(year): (
            [(date.fromisoformat(start), date.fromisoformat(end)) for start, end in row["breaks"]],
            Evidence(provider="国务院办公厅节假日安排", status="official", reference=row["reference"],
                     observed_at=datetime.fromisoformat(row["published_at"])),
        )
        for year, row in data.items()
    }


@dataclass(frozen=True)
class VenueDay:
    hours: Hours | None = None
    check: VenueDayCheck | None = None
    evidence: Evidence | None = None
    calendar_evidence: Evidence | None = None
    problem: Violation | None = None


def recorded_venue_day(request: TripRequest, canonical: str, rule: VisitRule, day: date) -> VenueDayCheck | None:
    aliases = rule.venue.aliases if rule.venue else []
    labels = {place_label(label) for label in (canonical, *aliases)}
    records = (days[day] for label, days in request.venue_checks.items() if day in days and place_label(label) in labels)

    def order(check):
        return local_datetime(check.checked_at), check.hours is None

    return max(records, key=order, default=None)


def venue_day(request: TripRequest, name: str, canonical: str, rule: VisitRule, day: date,
              checked_at: datetime, *, online: bool) -> VenueDay:
    if day in request.closures.get(name, []):
        return VenueDay(problem=Violation(code="temporary_closure", object_name=name, observed=str(day),
                                          limit="用户确认临时关闭"))
    check = recorded_venue_day(request, canonical, rule, day)
    if check is not None:
        evidence = check.as_evidence()
        if evidence.expired_at(checked_at):
            return VenueDay(problem=Violation(code="venue_check_expired", object_name=name, observed=str(day),
                                              limit="当日场馆证据已过期，请重新核验", evidence=evidence))
        if check.hours is not None:
            return VenueDay(hours=check.hours, check=check, evidence=evidence)
        return VenueDay(problem=Violation(code="temporary_closure", object_name=name, observed=str(day),
                                          limit="当日核验记录显示关闭", evidence=evidence))

    if online:
        for closure in rule.published_closures:
            if closure.start <= day <= closure.end:
                return VenueDay(problem=Violation(code="temporary_closure", object_name=name, observed=str(day),
                                                  limit="馆方公告明确闭馆", evidence=closure.evidence))

    if day not in rule.exceptions and rule.public_holidays_open and day.weekday() in rule.closed_weekdays:
        annual = public_holidays().get(day.year)
        if annual is None:
            return VenueDay(problem=Violation(code="holiday_unverified", object_name=name, observed=str(day),
                                              limit="需核验该年假期与当日开放安排"))
        windows, evidence = annual
        if any(start <= day <= end for start, end in windows):
            return VenueDay(hours=rule.hours, calendar_evidence=evidence)

    hours = rule.on(day)
    if hours is None:
        return VenueDay(problem=Violation(code="closed", object_name=name, observed=str(day), limit="闭馆日"))
    return VenueDay(hours=hours)
