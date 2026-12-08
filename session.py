import json
from contextlib import contextmanager
from datetime import datetime, timezone
from fcntl import LOCK_EX, flock
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from context import Conversation
from models import Plan
from observability import TurnTrace


class VersionConflict(RuntimeError):
    """The plan or conversation changed after this turn started."""


CandidateSource = Literal["demo_initial", "demo_delay", "agent", "form", "venue_check"]


class AdoptionEvent(BaseModel):
    version: int
    adopted_at: datetime | None = None


class PlanPublication(BaseModel):
    plan: Plan
    published_at: datetime | None = None
    source: CandidateSource | None = None
    trace: TurnTrace | None = None


class PublishedSession(BaseModel):
    plan_version: int = 0
    adopted_version: int | None = None
    conversation: Conversation = Field(default_factory=Conversation)
    adoptions: list[AdoptionEvent] = Field(default_factory=list)


class PlanStore:
    def __init__(self, root: Path):
        self.root = root

    @contextmanager
    def _locked(self, session_id):
        directory = self.root / session_id
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / ".lock").open("a") as lock_file:
            flock(lock_file, LOCK_EX)
            yield directory

    @staticmethod
    def _write(path, entity):
        temp = path.with_suffix(".tmp")
        temp.write_text(entity.model_dump_json(indent=2), encoding="utf-8")
        temp.replace(path)

    def _published(self, directory: Path) -> PublishedSession:
        head = directory / "state.json"
        if head.exists():
            current = PublishedSession.model_validate_json(head.read_text(encoding="utf-8"))
        else:
            legacy_versions = [int(path.stem) for path in directory.glob("*.json") if path.stem.isdigit()]
            legacy_chat = directory / "conversation.json"
            conversation = (Conversation.model_validate_json(legacy_chat.read_text(encoding="utf-8"))
                            if legacy_chat.exists() else Conversation())
            current = PublishedSession(plan_version=max(legacy_versions, default=0), conversation=conversation)
        if "adopted_version" not in current.model_fields_set:
            # Migrate the most recent usable plan from sessions predating explicit adoption.
            for version in range(current.plan_version, 0, -1):
                try:
                    plan = self._read_plan(directory, version)
                except FileNotFoundError:
                    continue
                if plan.can_adopt:
                    current.adopted_version = version
                    break
        return current

    def _publish(self, directory, current, conversation, plan, *, source=None, report=None):
        version = current.plan_version
        if plan is not None:
            if plan.version != version + 1:
                raise VersionConflict("此方案需要基于当前版本重新生成")
            version = plan.version
            plans = directory / "plans"
            plans.mkdir(exist_ok=True)
            trace = report.model_copy(update={"commit_status": "saved"}) if report else None
            publication = PlanPublication(plan=plan, source=source, trace=trace,
                                          published_at=datetime.now(timezone.utc))
            # The candidate and its provenance become visible together.
            self._write(plans / f"{version:06}.json", publication)
        self._write(directory / "state.json", current.model_copy(update={"plan_version": version,
                                                                         "conversation": conversation}))

    def save(self, session_id: str, plan: Plan):
        with self._locked(session_id) as directory:
            current = self._published(directory)
            self._publish(directory, current, current.conversation, plan)

    def conversation(self, session_id: str) -> Conversation:
        return self._published(self.root / session_id).conversation

    def commit_turn(self, session_id: str, base_revision: int, base_version: int,
                    state: Conversation, plan: Plan | None = None, *, source: CandidateSource | None = None,
                    report: TurnTrace | None = None) -> Conversation:
        with self._locked(session_id) as directory:
            current = self._published(directory)
            if current.plan_version != base_version:
                raise VersionConflict("另一个页面已更新行程，请基于最新版本重试")
            if current.conversation.revision != base_revision or state.revision != base_revision:
                raise VersionConflict("另一个页面已更新对话，请基于最新上下文重试")
            updated = state.committed()
            self._publish(directory, current, updated, plan, source=source, report=report)
            return updated

    def adopt(self, session_id: str, version: int, base_revision: int, *, as_of: datetime | None = None) -> Conversation:
        with self._locked(session_id) as directory:
            current = self._published(directory)
            if not version or current.plan_version != version:
                raise VersionConflict("候选行程已更新，请重新查看后确认")
            if current.adopted_version == version:
                return current.conversation
            if current.conversation.revision != base_revision:
                raise VersionConflict("行程条件已更新，请重新查看后确认")
            if current.conversation.draft:
                raise ValueError("有未核算的行程条件，请先重新核算")
            plan = self._read_plan(directory, version)
            if not plan.can_adopt:
                raise ValueError("只有通过校验且无待确认事项的行程可以采用")
            adopted_at = as_of or datetime.now(timezone.utc)
            expired = plan.expired_venue_names(adopted_at)
            if expired:
                raise ValueError("场馆证据已过期，请重新核验 · " + "、".join(expired))
            updated = current.conversation.committed()
            history = current.adoptions.copy()
            if current.adopted_version and not history:
                history.append(AdoptionEvent(version=current.adopted_version))
            history.append(AdoptionEvent(version=version, adopted_at=adopted_at))
            self._write(directory / "state.json", current.model_copy(update={
                "adopted_version": version, "conversation": updated, "adoptions": history,
            }))
            return updated

    def save_trace(self, session_id: str, report: TurnTrace):
        directory = self.root / session_id / "traces"
        directory.mkdir(parents=True, exist_ok=True)
        self._write(directory / f"{report.id}.json", report)

    def latest_trace(self, session_id: str) -> TurnTrace | None:
        directory = self.root / session_id / "traces"
        path = max(directory.glob("*.json"), key=lambda entry: entry.stat().st_mtime_ns, default=None)
        return TurnTrace.model_validate_json(path.read_text(encoding="utf-8")) if path else None

    def versions(self, session_id: str) -> list[int]:
        latest = self._published(self.root / session_id).plan_version
        return list(range(1, latest + 1))

    @staticmethod
    def _read_publication(directory: Path, version: int) -> PlanPublication:
        filename = f"{version:06}.json"
        current = directory / "plans" / filename
        path = current if current.exists() else directory / filename
        data = json.loads(path.read_text(encoding="utf-8"))
        if "plan" in data:
            return PlanPublication.model_validate(data)
        return PlanPublication(plan=Plan.model_validate(data))

    @classmethod
    def _read_plan(cls, directory: Path, version: int) -> Plan:
        return cls._read_publication(directory, version).plan

    def get(self, session_id: str, version: int) -> Plan:
        directory = self.root / session_id
        if version < 1 or version > self._published(directory).plan_version:
            raise FileNotFoundError(f"行程版本 {version} 尚未发布")
        return self._read_plan(directory, version)

    def snapshot(self, session_id: str) -> tuple[Plan | None, Conversation]:
        directory = self.root / session_id
        current = self._published(directory)
        plan = self._read_plan(directory, current.plan_version) if current.plan_version else None
        return plan, current.conversation

    def review_snapshot(self, session_id: str) -> tuple[Plan | None, Plan | None, Conversation]:
        directory = self.root / session_id
        current = self._published(directory)
        latest = self._read_plan(directory, current.plan_version) if current.plan_version else None
        adopted = latest if current.adopted_version == current.plan_version else None
        if current.adopted_version and adopted is None:
            adopted = self._read_plan(directory, current.adopted_version)
        return latest, adopted, current.conversation

    def trial_snapshot(self, session_id: str) -> tuple[list[PlanPublication], list[AdoptionEvent], int | None]:
        directory = self.root / session_id
        current = self._published(directory)
        versions = [self._read_publication(directory, version) for version in range(1, current.plan_version + 1)]
        legacy_versions = {item.plan.version for item in versions if item.published_at is None}
        if legacy_versions:
            traces = {}
            for file in (directory / "traces").glob("*.json"):
                trace = TurnTrace.model_validate_json(file.read_text(encoding="utf-8"))
                version = trace.result_version
                if version in legacy_versions and trace.commit_status == "saved" and trace.status == "completed":
                    traces[version] = None if version in traces else trace
            for item in versions:
                if item.plan.version in legacy_versions:
                    item.trace = traces.get(item.plan.version)
        return versions, current.adoptions, current.adopted_version

    def latest(self, session_id: str) -> Plan | None:
        return self.snapshot(session_id)[0]
