from datetime import date, datetime, time, timedelta
from typing import Literal

from cities import CITIES

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Mode = Literal["walking", "transit"]
Status = Literal["ready", "partial", "infeasible"]
Preference = Literal["balanced", "less_walking"]


class TripRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')

    city: str = "杭州"
    arrival: datetime
    departure: datetime
    station_in: str = "杭州东站"
    station_out: str = "杭州东站"
    travelers: int = Field(default=2, ge=1, le=12)
    rooms: int = Field(default=1, ge=1, le=12)
    budget_fen: int = Field(gt=0)
    hotel_name: str | None = None
    hotel_address: str | None = Field(default=None, description="酒店分店的地址或已确认商圈，与酒店名称分开填写")
    hotel_locked: bool = False
    hotel_total_fen: int | None = Field(default=None, ge=0)
    rail_total_fen: int = Field(default=0, ge=0)
    attractions: list[str] = Field(default_factory=lambda: ["杭州西湖博物馆·西博馆区"], min_length=1, max_length=3)
    visit_appointments: dict[str, datetime] = Field(default_factory=dict)
    closures: dict[str, list[date]] = Field(default_factory=dict)
    mode: Mode = "transit"
    preference: Preference = "balanced"
    walk_limit_m: int | None = Field(default=None, gt=0)
    return_buffer_min: int = Field(default=45, ge=15, le=180)

    @field_validator("arrival", "departure")
    @classmethod
    def local_time(cls, value: datetime) -> datetime:
        if value.tzinfo is not None:
            raise ValueError("请使用目的地当地时间，不带时区后缀")
        return value

    @model_validator(mode="after")
    def check_window(self):
        if self.city not in CITIES:
            raise ValueError(f"当前接入城市：{'、'.join(CITIES)}")
        if any(slot.tzinfo is not None for slot in self.visit_appointments.values()):
            raise ValueError("预约时间需使用目的地当地时间")
        if (set(self.visit_appointments) | set(self.closures)) - set(self.attractions):
            raise ValueError("预约和临时闭馆须关联已选景点")
        if self.arrival >= self.departure or (self.departure.date() - self.arrival.date()).days > 2:
            raise ValueError("请选择连续 1–3 天，并确保到站早于返程")
        if (self.hotel_locked or self.hotel_total_fen is not None or self.hotel_address) and not self.hotel_name:
            raise ValueError("锁定酒店或填入报价时需要酒店名称")
        if len(set(self.attractions)) != len(self.attractions):
            raise ValueError("请为每个景点只填写一次")
        return self

    @property
    def needs_lodging(self) -> bool:
        return self.hotel_name is not None or self.arrival.date() != self.departure.date()

    @property
    def dates(self) -> list[date]:
        return [self.arrival.date() + timedelta(days=i)
                for i in range((self.departure.date() - self.arrival.date()).days + 1)]

    @classmethod
    def demo(cls, **overrides):
        city = CITIES[overrides.get("city", "杭州")]
        return cls.model_validate({
            "arrival": "2026-12-07T13:00", "departure": "2026-12-09T16:00",
            "budget_fen": 200000, "hotel_name": city.demo_hotel,
            "station_in": city.station, "station_out": city.station, "attractions": [city.attraction],
            "hotel_locked": True, "hotel_total_fen": 72000, **overrides,
        })


class Evidence(BaseModel):
    provider: str
    status: Literal["queried", "official", "user", "simulated", "estimated", "unknown"]
    reference: str
    observed_at: datetime | None = None


class WeatherDay(BaseModel):
    day: date
    condition: str
    day_temp_c: int | None = None
    night_temp_c: int | None = None
    evidence: Evidence


class Place(BaseModel):
    id: str
    name: str
    address: str
    longitude: float | None = None
    latitude: float | None = None
    evidence: Evidence


class Hours(BaseModel):
    opens: time
    last_entry: time
    closes: time


class VenueIdentity(BaseModel):
    city: str
    aliases: list[str] = Field(min_length=1)
    address: str


class VisitRule(BaseModel):
    hours: Hours
    closed_weekdays: list[int] = Field(default_factory=list)
    exceptions: dict[date, Hours | None] = Field(default_factory=dict)
    duration_min: int = Field(gt=0)
    admission_fen: int | None = Field(default=None, ge=0)
    reservation: str | None = None
    venue: VenueIdentity | None = None
    evidence: Evidence

    def on(self, day: date) -> Hours | None:
        if day in self.exceptions:
            return self.exceptions[day]
        return None if day.weekday() in self.closed_weekdays else self.hours


class RouteLeg(BaseModel):
    origin: Place
    destination: Place
    start: datetime
    duration_min: int = Field(ge=0)
    walking_m: int | None = Field(default=None, ge=0)
    fare_fen: int | None = Field(default=None, ge=0)
    transfer_count: int | None = None
    details: list[str] = Field(default_factory=list)
    evidence: Evidence

    @property
    def end(self):
        return self.start + timedelta(minutes=self.duration_min)


class Visit(BaseModel):
    place: Place
    day: date
    start: datetime
    end: datetime
    rule: VisitRule


class StayQuote(BaseModel):
    hotel_id: str
    check_in: date
    check_out: date
    travelers: int
    rooms: int
    total_fen: int | None
    evidence: Evidence


class Violation(BaseModel):
    code: str
    object_name: str
    observed: str
    limit: str


class TraceEvent(BaseModel):
    tool: str
    reason: str
    status: str
    elapsed_ms: float


class Plan(BaseModel):
    version: int
    request: TripRequest
    status: Status
    hotel: Place | None = None
    quote: StayQuote | None = None
    visits: list[Visit] = Field(default_factory=list)
    legs: list[RouteLeg] = Field(default_factory=list)
    conflicts: list[Violation] = Field(default_factory=list)
    known_fen: int = 0
    pending: list[str] = Field(default_factory=list)
    scenario: str = "offline"
    trace: list[TraceEvent] = Field(default_factory=list)

    def remaining_fen(self):
        return self.request.budget_fen - self.known_fen
