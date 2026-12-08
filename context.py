"""Persist the facts supplied by the traveler plus a small clarification window."""

from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from models import TripRequest


class InvalidTripField(ValueError):
    def __init__(self, field: str, message: str):
        super().__init__(message)
        self.field = field


class Exchange(BaseModel):
    question: str
    answer: str


class HotelCandidate(BaseModel):
    name: str
    address: str


class Conversation(BaseModel):
    revision: int = 0
    draft: dict = Field(default_factory=dict)
    hotel_candidates: list[HotelCandidate] = Field(default_factory=list)
    hotel_candidates_revision: int = -1
    recent: list[Exchange] = Field(default_factory=list)

    def remember(self, fields: dict):
        clean = {}
        for name, value in fields.items():
            field = TripRequest.model_fields.get(name)
            if field is None:
                raise InvalidTripField(name, f"无法识别行程字段 {name}")
            adapter = TypeAdapter(field.rebuild_annotation())
            try:
                checked = adapter.validate_python(value)
            except ValidationError as exc:
                field_message = exc.errors(include_input=False)[0]["msg"]
                raise InvalidTripField(name, f"行程字段 {name} 无效：{field_message}") from None
            clean[name] = adapter.dump_python(checked, mode="json")
        for name in ("visit_appointments", "closures"):
            if name in clean:
                clean[name] = {**self.draft.get(name, {}), **clean[name]}
        return self.model_copy(update={"draft": {**self.draft, **clean}})

    def record(self, question: str, answer: str):
        exchange = Exchange(question=question[:600], answer=answer[:600])
        return self.model_copy(update={"recent": [*self.recent[-3:], exchange]})

    def offer_hotels(self, candidates):
        return self.model_copy(update={
            "hotel_candidates": [HotelCandidate.model_validate(row) for row in candidates[:5]],
            "hotel_candidates_revision": self.revision,
        })

    def committed(self):
        return self.model_copy(update={"revision": self.revision + 1})

    def model_context(self, include_recent=True, include_candidates=False):
        context = {
            "已收集的待确认条件": self.draft,
            "最近问答": [exchange.model_dump() for exchange in self.recent[-4:]] if include_recent else [],
        }
        if (include_candidates and self.hotel_candidates
                and self.hotel_candidates_revision >= self.revision - 2):
            context["待确认的酒店候选"] = [item.model_dump() for item in self.hotel_candidates]
        return context
